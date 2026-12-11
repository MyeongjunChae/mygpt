"""Built-in self tests: ``mygpt selftest``.

These tests are deliberately dependency-free (no pytest needed) so a fresh
checkout can verify itself on any machine.  The pytest suite in ``tests/``
imports the same functions where practical.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import torch

from . import console, paths
from .chats import chats_delete, chats_list, chats_load, chats_rename, chats_save
from .checkpoints import (
    checkpoint_meta,
    choose_checkpoint,
    load_checkpoint,
    save_checkpoint,
    save_stage,
    scan_checkpoints,
    sidecar_path,
)
from .config import GPTConfig, PRESETS, active_param_count, ffn_dim, mla_dims, param_count, preset_meta
from .corpus import build_corpus, summary_line
from .data import (
    build_sft_stream,
    collate,
    collect_repo_text,
    completion_len,
    detect_license,
    drop_repeated_lines,
    extract_text,
    full_seq,
    get_batch,
    get_sft_batch,
    iter_corpus_files,
    load_pairs,
    load_prefs,
    normalize_text,
    pair_seq,
    pad_batch,
    save_tokens,
    load_tokens,
    tokenize_text,
)
from .hardware import auto_fit, hw_profile, infer_bytes, kv_bytes_per_token, resolve_device, train_bytes
from .model import GPT, apply_rope, masked_ce, rope_cos_sin
from .posttrain import (
    RewardModel,
    dpo_loss,
    grpo,
    make_reward,
    rm_pair_loss,
    rm_score,
    run_extend,
    token_logps,
)
from .rag import (
    RagIndex,
    rag_build,
    rag_chunks,
    rag_clear_cache,
    rag_list,
    rag_load,
    rag_prompt,
    rag_query_hint,
    rag_sources,
    rag_tokens,
)
from .reference import causal_mask, scaled_dot_product_attention, split_heads
from .tokenizers import BPETokenizer, CharTokenizer, safe_encode, tok_from_state
from .train import make_optimizer, make_scheduler

TESTS: list = []


def test(fn):
    TESTS.append(fn)
    return fn


def raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as exc:  # wrong exception type
        raise AssertionError(f"expected {exc_type.__name__}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"expected {exc_type.__name__}, nothing was raised")


def tiny_cfg(**changes) -> GPTConfig:
    base = dict(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
        arch="modern",
        n_kv_head=2,
    )
    base.update(changes)
    return GPTConfig(**base)


def write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


@contextlib.contextmanager
def patched_paths(**changes):
    old = {key: getattr(paths, key) for key in changes}
    for key, value in changes.items():
        setattr(paths, key, value)
    try:
        yield
    finally:
        for key, value in old.items():
            setattr(paths, key, value)


# ---------------------------------------------------------------------------
# Config and parameter accounting
# ---------------------------------------------------------------------------


@test
def config_validates_widths() -> None:
    raises(ValueError, GPTConfig, 64, 32, 2, 5, 32)  # 32 not divisible by 5
    raises(ValueError, GPTConfig, 64, 32, 2, 3, 32)  # RoPE needs even head dim
    raises(ValueError, GPTConfig, 0, 32, 2, 4, 32)
    raises(ValueError, GPTConfig, 64, 32, 2, 4, 32, 0.1, "gpt2", 0, 0, 4)  # gpt2 + MoE
    cfg = GPTConfig(64, 32, 2, 4, 32)
    assert cfg.block_size == 32


@test
def config_13b_preset_is_correct() -> None:
    cfg = PRESETS["gpt3-13B"]
    assert cfg.n_embd == 5120
    assert cfg.n_embd % cfg.n_head == 0
    # The original file had 5140, which crashes at construction time.
    raises(ValueError, GPTConfig, 50257, 2048, 40, 40, 5140)


@test
def config_presets_are_valid() -> None:
    for name, cfg in PRESETS.items():
        assert cfg.vocab_size > 0 and cfg.n_layer > 0, name
        if cfg.arch == "gpt2":
            assert (cfg.n_expert, cfg.n_mtp) == (0, 0), name
        assert param_count(cfg) > 0, name
        meta = preset_meta(name, cfg)
        assert meta["name"] == name and meta["params"] == param_count(cfg)


@test
def param_count_matches_model() -> None:
    for name in ("cpu-demo", "modern-demo", "modern-moe-demo", "modern-10m"):
        cfg = PRESETS[name]
        model = GPT(cfg)
        assert model.num_params() == param_count(cfg), name
        assert model.total_params() == param_count(cfg, non_embedding=False), name


@test
def param_count_gpt2_known_value() -> None:
    # GPT-2 124M: 12 layers, d=768 -> 85,056,000 non-embedding parameters.
    assert param_count(PRESETS["gpt2"]) == 85_056_000
    assert active_param_count(PRESETS["gpt2"]) == param_count(PRESETS["gpt2"])


@test
def modern_helpers_are_consistent() -> None:
    cfg = tiny_cfg(ffn_hidden=48)
    assert ffn_dim(cfg) == 48
    assert ffn_dim(tiny_cfg()) % 8 == 0
    ml = tiny_cfg(attn="mla", kv_rank=8, rope_dim=4)
    assert mla_dims(ml) == (8, 4)
    moe = tiny_cfg(n_expert=4, n_expert_used=2, ffn_hidden=16)
    assert active_param_count(moe) < param_count(moe)
    assert preset_meta("x", moe)["active_params"] == active_param_count(moe)


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------


@test
def char_tokenizer_roundtrip() -> None:
    tok = CharTokenizer("abcabc")
    ids = tok.encode("cab")
    assert tok.decode(ids) == "cab"
    assert tok.vocab_size == 3
    raises(ValueError, tok.encode, "z")
    raises(ValueError, tok.decode, [99])
    clone = tok_from_state(tok.state())
    assert clone.decode(clone.encode("abc")) == "abc"
    assert clone.signature() == tok.signature()


@test
def bpe_tokenizer_roundtrip_and_compression() -> None:
    text = ("the quick brown fox jumps over the lazy dog. " * 40)
    tok = BPETokenizer(text, vocab_size=300, max_train_chars=None)
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert len(ids) < len(text)
    assert tok.vocab_size <= 300
    clone = tok_from_state(tok.state())
    assert clone.encode(text) == ids
    raises(ValueError, tok.encode, "€")


@test
def bpe_encode_matches_naive_merges() -> None:
    text = "banana bandana ananas banana"
    tok = BPETokenizer(text, vocab_size=280, max_train_chars=None)
    expected = list(tok.encode(text))
    naive = [tok.char_to_id[c] for c in text]
    for pair, new_id in tok.merges:
        out = []
        i = 0
        while i < len(naive):
            if i + 1 < len(naive) and (naive[i], naive[i + 1]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(naive[i])
                i += 1
        naive = out
    assert naive == expected


@test
def bpe_merge_helper() -> None:
    from .tokenizers import _merge

    assert _merge([1, 2, 1, 2, 3], (1, 2), 9) == [9, 9, 3]
    assert _merge([1, 1, 1], (1, 1), 9) == [9, 1]


@test
def safe_encode_replaces_one_for_one() -> None:
    tok = CharTokenizer("ab ")
    ids, unknown = safe_encode(tok, "a€b")
    assert unknown == 1
    assert len(tok.decode(ids)) == 3
    raises(ValueError, safe_encode, CharTokenizer(""), "a")


# ---------------------------------------------------------------------------
# Reference attention and model
# ---------------------------------------------------------------------------


@test
def reference_attention_is_causal() -> None:
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(2, 2, 4, 3)).astype(np.float32)
    K = rng.normal(size=(2, 2, 4, 3)).astype(np.float32)
    V = rng.normal(size=(2, 2, 4, 3)).astype(np.float32)
    out, weights = scaled_dot_product_attention(Q, K, V)
    assert out.shape == Q.shape
    assert np.allclose(weights[..., 0, 1:], 0.0)
    assert np.allclose(weights[..., 0, 0], 1.0)
    assert np.allclose(weights.sum(-1), 1.0, atol=1e-5)
    assert causal_mask(3)[0, 2] < -1e8
    x = rng.normal(size=(1, 4, 8)).astype(np.float32)
    heads = split_heads(x, 2)
    assert heads.shape == (1, 2, 4, 4)


@test
def model_forward_and_loss() -> None:
    torch.manual_seed(0)
    model = GPT(tiny_cfg()).eval()
    x = torch.randint(0, 64, (2, 16))
    logits, loss = model(x)
    assert logits.shape == (2, 16, 64)
    assert loss is None
    _, loss = model(x, torch.roll(x, -1, dims=1))
    assert loss is not None and torch.isfinite(loss)
    assert masked_ce(torch.zeros(1, 2, 3), torch.tensor([[-100, -100]])).item() == 0.0


@test
def model_is_causal() -> None:
    torch.manual_seed(0)
    model = GPT(tiny_cfg()).eval()
    x = torch.randint(0, 64, (1, 12))
    changed = x.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 64
    a = model(x)[0]
    b = model(changed)[0]
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)


@test
def kv_cache_matches_full_forward() -> None:
    for cfg in (tiny_cfg(), tiny_cfg(arch="gpt2", n_kv_head=0), tiny_cfg(attn="mla", kv_rank=8, rope_dim=4)):
        torch.manual_seed(0)
        model = GPT(cfg).eval()
        x = torch.randint(0, 64, (1, 12))
        full = model(x)[0]
        kv = [None] * cfg.n_layer
        first = model(x[:, :5], kv=kv)[0]
        second = model(x[:, 5:], kv=kv)[0]
        merged = torch.cat([first, second], dim=1)
        assert torch.allclose(merged, full, atol=1e-5), cfg.attn
        assert kv[0] is not None


@test
def generate_with_cache_and_sampling() -> None:
    torch.manual_seed(0)
    model = GPT(tiny_cfg()).eval()
    prompt = torch.tensor([[1, 2, 3]])
    greedy = model.generate(prompt, 5, temperature=0.0)
    assert greedy.shape == (1, 8)
    assert greedy[0, :3].tolist() == [1, 2, 3]
    torch.manual_seed(3)
    sample = model.generate(
        prompt, 4, temperature=1.1, top_k=12, top_p=0.9, repetition_penalty=1.2
    )
    assert sample.shape == (1, 7)
    raises(ValueError, model.generate, torch.zeros(0, dtype=torch.long), 1)
    raises(ValueError, model.generate, prompt, -1)


@test
def model_variants_forward() -> None:
    torch.manual_seed(0)
    moe = tiny_cfg(
        n_expert=4, n_expert_used=2, n_shared_expert=1, ffn_hidden=16, n_layer=1
    )
    m = GPT(moe).train()
    x = torch.randint(0, 64, (2, 8))
    logits, loss = m(x, x)
    assert logits.shape == (2, 8, 64) and torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)

    mtp = tiny_cfg(n_mtp=1, n_layer=1)
    m2 = GPT(mtp).train()
    _, loss2 = m2(x, x)
    assert loss2 is not None and torch.isfinite(loss2)

    mla = GPT(tiny_cfg(attn="mla", kv_rank=8, rope_dim=4, n_layer=1)).eval()
    logits3, _ = mla(x)
    assert logits3.shape == (2, 8, 64)


@test
def rope_extension_works() -> None:
    cfg = tiny_cfg(rope_scale=2.0, rope_orig_ctx=16, block_size=32)
    model = GPT(cfg).eval()
    logits, _ = model(torch.randint(0, 64, (1, 20)))
    assert logits.shape == (1, 20, 64)
    cos, sin = rope_cos_sin(4, 8, 10000.0, "cpu", start=10, scale=2.0, orig_ctx=16)
    assert cos.shape == sin.shape == (4, 4)
    x = torch.randn(1, 2, 4, 8)
    assert apply_rope(x, cos, sin).shape == x.shape


@test
def attention_backend_selects_correctly_for_gqa() -> None:
    from .model import _sdpa

    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 2, 3, 8)
    v = torch.randn(2, 2, 3, 8)
    out = _sdpa(q, k, v, 0, 0.0, gqa=True)
    assert out.shape == (2, 4, 3, 8)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


@test
def batching_is_correct() -> None:
    data = np.arange(100, dtype=np.int32)
    x, y = get_batch(data, 8, 4)
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert int(y[0, -1]) == int(x[0, 0]) + 8
    raises(ValueError, get_batch, np.arange(4), 8, 2)


@test
def tokenization_helpers() -> None:
    tok = CharTokenizer("abcdef\n")
    text = ("abc\ndef\n" * 40)
    ids = tokenize_text(tok, text, chunk_chars=7)
    assert ids.dtype == np.int32
    assert ids.tolist() == tok.encode(text)
    small = tokenize_text(tok, "abc")
    assert small.tolist() == tok.encode("abc")


@test
def token_file_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "tokens.npy")
        arr = np.arange(50, dtype=np.int32)
        save_tokens(path, arr)
        assert load_tokens(path).tolist() == arr.tolist()
        assert load_tokens(path, mmap=False).dtype == np.int32


@test
def sft_streams_and_masks() -> None:
    tok = CharTokenizer("abcdefghij ")
    ids, mask = build_sft_stream([("a", "bc"), ("d", "ef")], tok)
    assert len(ids) == len(mask)
    assert mask.sum() == 8
    x, y = get_sft_batch(ids, np.zeros_like(mask), 4, 2, rng=np.random.default_rng(0))
    assert x.shape == y.shape == (2, 4)
    assert (y == -100).all()
    x1, y1 = pair_seq(tok, "ab", "cd", 16)
    assert len(x1) == len(y1)
    assert all(value == -100 for value in y1[:3])
    seq = full_seq(tok, "ab", "cd", 6)
    assert 0 < len(seq) <= 6


@test
def pair_and_preference_files() -> None:
    with tempfile.TemporaryDirectory() as td:
        pairs_jsonl = os.path.join(td, "pairs.jsonl")
        write_text(pairs_jsonl, '{"prompt": "q1", "response": "a1"}\n{"instruction": "q2", "output": "a2"}\n')
        assert load_pairs(pairs_jsonl) == [("q1", "a1"), ("q2", "a2")]
        pairs_txt = os.path.join(td, "pairs.txt")
        write_text(pairs_txt, "Q: hello\nA: world\n\nQ: foo\nA: bar\n")
        assert load_pairs(pairs_txt) == [("hello", "world"), ("foo", "bar")]
        pairs_arr = os.path.join(td, "pairs.json")
        write_text(pairs_arr, '[{"q": "a", "a": "b"}, {"q": "c", "a": "d"}]')
        assert load_pairs(pairs_arr) == [("a", "b"), ("c", "d")]
        prefs = os.path.join(td, "prefs.jsonl")
        write_text(prefs, '{"prompt": "p", "chosen": "c", "rejected": "r"}\n')
        assert load_prefs(prefs) == [("p", "c", "r")]
        bad = os.path.join(td, "bad.jsonl")
        write_text(bad, '{"prompt": "p"}\n')
        raises(ValueError, load_prefs, bad)
        bom_pairs = os.path.join(td, "bom.jsonl")
        with open(bom_pairs, "wb") as fh:
            fh.write(b'\xef\xbb\xbf{"prompt": "bom", "response": "ok"}\n')
        assert load_pairs(bom_pairs) == [("bom", "ok")]
        bom_prefs = os.path.join(td, "bom_prefs.jsonl")
        with open(bom_prefs, "wb") as fh:
            fh.write(b'\xef\xbb\xbf{"prompt": "p", "chosen": "c", "rejected": "r"}\n')
        assert load_prefs(bom_prefs) == [("p", "c", "r")]


@test
def collation_and_padding() -> None:
    X, Y = collate([([1, 2, 3], [2, 3, 4]), ([5], [6])])
    assert X.tolist() == [[1, 2, 3], [5, 0, 0]]
    assert Y.tolist() == [[2, 3, 4], [6, -100, -100]]
    P, L = pad_batch([[1, 2], [3]])
    assert P.tolist() == [[1, 2], [3, 0]] and L.tolist() == [2, 1]
    raises(ValueError, collate, [])
    raises(ValueError, pad_batch, [])


@test
def completion_stops_at_blank_line() -> None:
    tok = CharTokenizer("\nab")
    n, text = completion_len(tok, [1, 2, 0, 0], "\n\n")
    assert n == 4 and text == "ab"


@test
def text_normalisation_and_page_cleanup() -> None:
    assert normalize_text("a\r\nb\x00c") == "a\nbc"
    text = "header\n" * 30 + "real content line that is long enough to keep\n" + "1\n"
    cleaned = normalize_text(drop_repeated_lines(text))
    assert "header" not in cleaned
    assert "real content" in cleaned


# ---------------------------------------------------------------------------
# Corpus reading
# ---------------------------------------------------------------------------


@test
def plain_and_docx_extraction() -> None:
    import zipfile

    with tempfile.TemporaryDirectory() as td:
        txt = os.path.join(td, "a.txt")
        write_text(txt, "hello world")
        assert extract_text(txt) == "hello world"
        docx = os.path.join(td, "a.docx")
        with zipfile.ZipFile(docx, "w") as zf:
            zf.writestr(
                "word/document.xml",
                "<w:document><w:p><w:t>Hello</w:t></w:p><w:p><w:t>World</w:t></w:p></w:document>",
            )
        assert extract_text(docx) == "Hello\nWorld"
        raises(ValueError, extract_text, os.path.join(td, "a.bin"))


@test
def corpus_iteration_skips_junk() -> None:
    with tempfile.TemporaryDirectory() as td:
        write_text(os.path.join(td, "a.txt"), "a")
        write_text(os.path.join(td, "b.py"), "print(1)")
        write_text(os.path.join(td, "c.bin"), "x")
        os.makedirs(os.path.join(td, ".git"))
        write_text(os.path.join(td, ".git", "config"), "x")
        found = [os.path.basename(p) for p in iter_corpus_files(td, recursive=True)]
        assert found == ["a.txt", "b.py"]


@test
def corpus_build_dedupes_and_writes_manifest() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        write_text(os.path.join(src, "a.txt"), "hello world " * 20)
        write_text(os.path.join(src, "b.txt"), "hello world " * 20)
        write_text(os.path.join(src, "tiny.txt"), "hi")
        out = os.path.join(td, "out", "corpus.txt")
        summary = build_corpus([src], out, min_chars=20)
        assert summary["stats"]["ok"] == 1
        assert summary["stats"]["duplicates"] == 1
        assert summary["stats"]["skipped"] == 1
        assert os.path.exists(out) and os.path.exists(out + ".manifest.json")
        text = open(out, encoding="utf-8").read()
        assert "# FILE: a.txt" in text
        assert "files 3" in summary_line(summary)
        dry = build_corpus([src], None, min_chars=20)
        assert dry.get("manifest") is None


@test
def corpus_resume_keeps_document_order() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        for name, word in (("a.txt", "alpha"), ("b.txt", "beta"), ("c.txt", "gamma")):
            write_text(os.path.join(src, name), (word + " ") * 40)
        fresh = os.path.join(td, "fresh.txt")
        build_corpus([src], fresh, min_chars=20)
        resumed = os.path.join(td, "resumed.txt")
        build_corpus([src], resumed, min_chars=20, resume=True)
        expected = open(fresh, encoding="utf-8").read()
        assert open(resumed, encoding="utf-8").read() == expected
        # mix cache hits and misses: a/c changed, b still cached
        os.utime(os.path.join(src, "a.txt"), None)
        os.utime(os.path.join(src, "c.txt"), None)
        os.remove(resumed)
        build_corpus([src], resumed, min_chars=20, resume=True)
        text = open(resumed, encoding="utf-8").read()
        assert text == expected
        assert text.index("# FILE: a.txt") < text.index("# FILE: b.txt") < text.index("# FILE: c.txt")


@test
def repository_text_and_license() -> None:
    with tempfile.TemporaryDirectory() as td:
        write_text(os.path.join(td, "LICENSE"), "MIT License\nPermission is hereby granted, free of charge")
        write_text(os.path.join(td, "pkg", "app.py"), "print('hi')")
        # extensionless documents and a BOM-prefixed README are common on GitHub
        with open(os.path.join(td, "README"), "wb") as fh:
            fh.write(b"\xef\xbb\xbfhello from the readme")
        text, stats = collect_repo_text(td)
        assert "# FILE: pkg/app.py" in text
        assert "# FILE: README\nhello from the readme" in text
        assert stats["files"] == 3
        assert detect_license(td) == "MIT"
        # generic folder loads must not pick up extensionless files by default
        found = [os.path.basename(p) for p in iter_corpus_files(td, recursive=True)]
        assert found == ["app.py"]


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


@test
def checkpoint_roundtrip_and_sidecar() -> None:
    torch.manual_seed(0)
    cfg = tiny_cfg(arch="gpt2", n_kv_head=0)
    model = GPT(cfg).eval()
    tok = CharTokenizer("abcdef")
    hw = {"device": "cpu", "name": "test", "mem_bytes": 8 * 1024**3, "weight_bytes": 4, "act_bytes": 4}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "model.pt")
        save_checkpoint(model, tok, path, {"stage": "pretrain", "nats_per_char": 1.25})
        assert os.path.exists(path) and os.path.exists(sidecar_path(path))
        meta = checkpoint_meta(path)
        assert meta["config"]["n_embd"] == 32
        loaded, tok2, meta2, cfg2 = load_checkpoint(path)
        assert tok2.encode("abc") == tok.encode("abc")
        assert meta2["stage"] == "pretrain" and cfg2.arch == "gpt2"
        x = torch.randint(0, 64, (1, 8))
        assert torch.allclose(model(x)[0], loaded(x)[0], atol=1e-6)
        scanned = scan_checkpoints(hw, ckpt_dir=td)
        assert len(scanned) == 1
        pick = choose_checkpoint(scanned, 8 * 1024**3)
        assert pick["path"] == os.path.normpath(path)
        staged = save_stage(model, tok, path, meta2, "sft", {"val_loss": 0.5}, ckpt_dir=td)
        assert os.path.exists(staged) and staged.endswith(".pt")
        staged_meta = checkpoint_meta(staged)
        assert staged_meta["meta"]["stage"] == "sft"
        from .inference import do_generate

        torch.manual_seed(0)
        first = do_generate("abc", 2, 0.0, None, checkpoint=path)
        torch.manual_seed(0)
        second = do_generate("abc", 2, 0.0, None, checkpoint=path)
        assert first == second and first.startswith("abc")


@test
def checkpoint_scan_ignores_broken_files() -> None:
    hw = hw_profile("cpu")
    with tempfile.TemporaryDirectory() as td:
        write_text(os.path.join(td, "broken.pt"), "not a checkpoint")
        assert scan_checkpoints(hw, ckpt_dir=td) == []


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------


@test
def rag_chunking_and_korean_tokens() -> None:
    text = ("문장 하나. " * 10 + "\n" + "another sentence. " * 10)
    chunks = rag_chunks(text, size=80, overlap=10)
    assert len(chunks) > 1 and all(chunks)
    tokens = rag_tokens("한국어 검색 테스트 helloWorld")
    assert "한국" in tokens and "검색" in tokens
    assert "helloworld" in tokens


@test
def rag_index_search() -> None:
    index = RagIndex(
        [
            {"src": "cats.txt", "text": "the cat sat on the warm mat"},
            {"src": "physics.txt", "text": "quantum physics describes tiny particles"},
            {"src": "empty.txt", "text": "nothing relevant here at all"},
        ]
    )
    hits = index.search("cat mat", k=2)
    assert hits and hits[0][1]["src"] == "cats.txt"
    assert index.stats()["chunks"] == 3
    assert index.search("xylophone", k=2) == []
    assert rag_query_hint("양자 얽힘")
    assert rag_query_hint("quantum entanglement") is None


@test
def rag_build_and_load() -> None:
    with tempfile.TemporaryDirectory() as td:
        data = os.path.join(td, "data")
        write_text(os.path.join(data, "doc.txt"), "alpha beta gamma. " * 30)
        index_dir = os.path.join(td, "idx")
        summary = rag_build([os.path.join(data, "doc.txt")], "test", rag_dir=index_dir)
        assert summary["docs"] == 1 and summary["chunks"] >= 1
        index = rag_load("test", rag_dir=index_dir)
        assert index.search("alpha", k=1)
        assert os.path.exists(os.path.join(index_dir, "test.json.bm25.npz"))
        rag_clear_cache()
        reloaded = rag_load("test", rag_dir=index_dir)
        assert reloaded.search("alpha", k=1)
        assert reloaded.stats()["terms"] == index.stats()["terms"]
        assert rag_list(rag_dir=index_dir) == ["test"]
        raises(ValueError, rag_build, [os.path.join(data, "doc.txt")], "../bad", rag_dir=index_dir)
        raises(ValueError, rag_load, "../bad", rag_dir=index_dir)


@test
def rag_sources_and_prompt() -> None:
    with tempfile.TemporaryDirectory() as td:
        data = os.path.join(td, "data")
        write_text(os.path.join(data, "a.txt"), "a")
        write_text(os.path.join(data, "skip.bin"), "b")
        os.makedirs(os.path.join(data, "github"))
        write_text(os.path.join(data, "github", "repo.txt"), "r")
        with patched_paths(DATA_DIR=data):
            assert rag_sources("__all__") == [os.path.join(data, "a.txt")]
            assert rag_sources("__github__") == [os.path.join(data, "github", "repo.txt")]
            assert rag_sources("a.txt") == [os.path.join(data, "a.txt")]
            assert rag_sources("__corpus__") == []
            assert rag_sources("../a.txt") == [os.path.join(data, "a.txt")]
            raises(ValueError, rag_sources, "../nope.txt")
        prompt = rag_prompt("context " * 200, "question", block_size=128, reserve=32)
        assert prompt.endswith("Q: question\nA: ") and len(prompt) <= 128


# ---------------------------------------------------------------------------
# Chat history store
# ---------------------------------------------------------------------------


@test
def chats_crud_and_safety() -> None:
    with tempfile.TemporaryDirectory() as td:
        cid = chats_save(
            td,
            {
                "mode": "chat",
                "history": "Q: hi\nA: ",
                "messages": [
                    {"role": "user", "text": "hi"},
                    {"role": "bot", "parts": [["hello", False]]},
                ],
            },
        )
        assert len(cid) == 12
        listing = chats_list(td)
        assert listing and listing[0]["id"] == cid and listing[0]["title"] == "hi"
        chat = chats_load(td, cid)
        assert chat["messages"][1]["parts"][0][0] == "hello"
        assert chats_rename(td, cid, "renamed") and chats_load(td, cid)["title"] == "renamed"
        assert chats_load(td, "../../etc/passwd") is None
        assert not chats_delete(td, "../x")
        assert chats_delete(td, cid) and chats_list(td) == []
        raises(ValueError, chats_save, td, {"messages": "no"})


# ---------------------------------------------------------------------------
# Post-training pieces
# ---------------------------------------------------------------------------


@test
def dpo_loss_is_sane() -> None:
    torch.manual_seed(0)
    cfg = tiny_cfg(n_layer=1, n_embd=16, n_head=4, n_kv_head=2)
    policy = GPT(cfg)
    ref = copy.deepcopy(policy).eval()
    X = torch.randint(0, 64, (4, 8))
    Y = X.clone()
    loss, acc = dpo_loss(policy, ref, X, Y, beta=0.1)
    assert torch.isfinite(loss)
    assert 0.0 <= acc <= 1.0
    logp, mask = token_logps(policy, X, Y)
    assert logp.shape == (4, 8) and mask.sum() == 32


@test
def reward_model_scores_pairs() -> None:
    torch.manual_seed(0)
    cfg = tiny_cfg(n_layer=1, n_embd=32, n_head=4, n_kv_head=2, block_size=24)
    rm = RewardModel(GPT(cfg)).eval()
    tok = CharTokenizer("Q: abcd\n")
    loss, acc = rm_pair_loss(rm, tok, [("a", "bc", "dd"), ("b", "cd", "aa")], 12)
    assert torch.isfinite(loss) and 0.0 <= acc <= 1.0
    score = rm_score(rm, tok, "a", "bc")
    assert isinstance(score, float)
    reward = make_reward("match:^bc")
    assert reward("a", "bcdef") == 1.0 and reward("a", "no") == 0.0
    chars = make_reward("chars:ab")
    assert chars("q", "abzz") == 0.5
    raises(SystemExit, make_reward, "unknown:x")
    raises(SystemExit, make_reward, "match:(")


@test
def grpo_runs_one_step() -> None:
    torch.manual_seed(0)
    tok = CharTokenizer("Q: a\nA: ")
    cfg = tiny_cfg(
        vocab_size=tok.vocab_size, n_layer=1, n_embd=32, n_head=4, n_kv_head=2, block_size=32
    )
    policy = GPT(cfg)
    ref = copy.deepcopy(policy).eval()
    reward = make_reward("chars:a")
    history = grpo(
        policy,
        ref,
        tok,
        ["a"],
        reward,
        steps=1,
        group=2,
        per_step=1,
        max_new=4,
        device="cpu",
    )
    assert len(history) == 1
    assert math.isfinite(history[0])


@test
def context_extension_saves_checkpoint() -> None:
    torch.manual_seed(0)
    cfg = tiny_cfg(n_layer=1, n_embd=32, n_head=4, n_kv_head=2, block_size=32)
    model = GPT(cfg).eval()
    tok = CharTokenizer("abcdef")
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "base.pt")
        save_checkpoint(model, tok, path, {"stage": "pretrain", "nats_per_char": 1.0})
        args = argparse.Namespace(base=path, ctx=64, device="cpu", ckpt_dir=td)
        out = run_extend(args)
        assert os.path.exists(out)
        loaded, _, _, new_cfg = load_checkpoint(out)
        assert new_cfg.block_size == 64 and new_cfg.rope_scale == 2.0
        assert loaded.config.block_size == 64


# ---------------------------------------------------------------------------
# Hardware helpers
# ---------------------------------------------------------------------------


@test
def hardware_estimates_are_positive() -> None:
    hw = hw_profile("cpu")
    cfg = PRESETS["cpu-demo"]
    assert resolve_device("cpu") == "cpu"
    assert train_bytes(cfg, hw, 4) > infer_bytes(cfg, hw) > 0
    assert kv_bytes_per_token(cfg) > 0
    mla = tiny_cfg(attn="mla")
    assert kv_bytes_per_token(mla) > 0
    name, chosen, fits = auto_fit(hw, 64, 32, 2, n_tokens=100_000)
    assert isinstance(name, str) and chosen.vocab_size == 64 and fits in (True, False)


@test
def optimizer_and_scheduler_step() -> None:
    model = GPT(tiny_cfg(n_layer=1))
    opt = make_optimizer(model, 1e-3, 0.1, "cpu")
    sched = make_scheduler(opt, 10, 2)
    x = torch.randint(0, 64, (1, 8))
    _, loss = model(x, x)
    loss.backward()
    opt.step()
    sched.step()
    assert 0.0 <= sched.get_last_lr()[0] <= 1e-3


@test
def auto_fit_caps_parameters_by_data() -> None:
    hw = {
        "device": "cpu",
        "name": "test",
        "mem_bytes": 2 * 1024**3,
        "weight_bytes": 4,
        "act_bytes": 4,
    }
    _, capped, _ = auto_fit(hw, 64, 32, 2, n_tokens=2_000_000)
    _, uncapped, _ = auto_fit(hw, 64, 32, 2, n_tokens=2_000_000, data_cap=False)
    assert param_count(capped) <= 1_000_000
    assert param_count(uncapped) >= param_count(capped)
    _, tiny, _ = auto_fit(hw, 64, 32, 2, n_tokens=10_000)
    assert param_count(tiny) <= 1_000_000


# ---------------------------------------------------------------------------
# Paths and web
# ---------------------------------------------------------------------------


@test
def paths_reject_absolute_components() -> None:
    assert paths.data_path("a.txt").endswith(os.path.join("data", "a.txt"))
    raises(ValueError, paths.data_path, os.path.abspath("x"))


def _multipart(field: str, filename: str, data: bytes, boundary: str = "----mygptboundary"):
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


@test
def web_api_end_to_end() -> None:
    from .web import Handler, _resolve_data

    with tempfile.TemporaryDirectory() as td:
        data = os.path.join(td, "data")
        ckpt = os.path.join(td, "ckpt")
        chats = os.path.join(td, "chats")
        rag_dir = os.path.join(td, "rag")
        for directory in (data, ckpt, chats, rag_dir):
            os.makedirs(directory, exist_ok=True)
        write_text(os.path.join(data, "doc.txt"), "alpha beta gamma delta. " * 40)
        with patched_paths(
            DATA_DIR=data,
            CKPT_DIR=ckpt,
            CHAT_DIR=chats,
            RAG_DIR=rag_dir,
            LEGACY_CKPT=os.path.join(td, "none.pt"),
        ):
            assert _resolve_data("doc.txt") == os.path.join(data, "doc.txt")
            raises(ValueError, _resolve_data, "../x.txt")
            raises(ValueError, _resolve_data, os.path.abspath("x"))
            console.reset_log()
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            httpd.daemon_threads = True
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{port}"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

            def call(path, payload=None, method=None, headers=None):
                body = json.dumps(payload).encode("utf-8") if payload is not None else None
                req = urllib.request.Request(
                    base + path,
                    data=body,
                    method=method,
                    headers={"Content-Type": "application/json", **(headers or {})},
                )
                try:
                    with opener.open(req, timeout=15) as resp:
                        return json.load(resp)
                except urllib.error.HTTPError as exc:
                    return json.load(exc)

            try:
                assert call("/api/health")["ok"] is True
                meta = call("/api/meta")
                assert "auto" in meta["presets"] and "custom" in meta["presets"]
                assert "doc.txt" in meta["files"]
                model_info = call("/api/model")
                assert model_info["model"] is None and model_info["count"] == 0
                assert call("/api/status")["running"] is False

                saved = call(
                    "/api/chats/save",
                    {"mode": "chat", "history": "", "messages": [{"role": "user", "text": "hello"}]},
                )
                cid = saved["id"]
                assert call("/api/chats")["chats"][0]["id"] == cid
                assert call(f"/api/chats/{cid}")["title"] == "hello"
                assert call("/api/chats/rename", {"id": cid, "title": "new"})["ok"] is True
                assert call(f"/api/chats/{cid}", method="DELETE")["ok"] is True

                built = call("/api/rag/build", {"name": "docs", "source": "__all__"})
                assert built["docs"] == 1 and built["chunks"] >= 1
                found = call("/api/rag/search", {"index": "docs", "q": "alpha"})
                assert found["results"] and found["results"][0]["src"] == "doc.txt"
                missing = call("/api/rag/search", {"index": "docs", "q": "양자 얽힘"})
                assert not missing["results"] and missing.get("hint")
                assert "docs" in call("/api/rag")["indexes"]

                no_model = call("/api/generate", {"prompt": "hi", "tokens": 2})
                assert "error" in no_model
                assert "error" in call("/api/train", {"data": "missing.txt"})
                assert "error" in call("/api/train", {"data": "../x.txt"})

                body, ctype = _multipart("files", "upload.txt", "uploaded text ".encode())
                req = urllib.request.Request(
                    base + "/api/upload", data=body, headers={"Content-Type": ctype}
                )
                with opener.open(req, timeout=15) as resp:
                    uploaded = json.load(resp)
                assert "1개 파일 저장됨" in uploaded["msg"]
                assert "upload.txt" in uploaded["files"]
                bad_body, bad_ctype = _multipart("files", "evil.exe", b"MZ")
                req = urllib.request.Request(
                    base + "/api/upload", data=bad_body, headers={"Content-Type": bad_ctype}
                )
                try:
                    with opener.open(req, timeout=15) as resp:
                        assert "error" in json.load(resp)
                except urllib.error.HTTPError as exc:
                    assert "error" in json.load(exc)
            finally:
                httpd.shutdown()
                httpd.server_close()
                thread.join(timeout=5)
                console.WEB_LOG = None


@test
def web_ui_has_no_innerhtml() -> None:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
    html = open(path, encoding="utf-8").read()
    assert "innerHTML" not in html
    assert "textContent" in html
    assert "mygpt" in html and "문답" in html
    assert "/api/status" in html and "/api/rag/build" in html


@test
def web_server_ignores_client_hangup() -> None:
    import contextlib
    import io

    from .web import _Server

    server = object.__new__(_Server)
    logs = io.StringIO()
    with contextlib.redirect_stderr(logs):
        for exc in (ConnectionResetError("reset"), ConnectionAbortedError("aborted"), BrokenPipeError("pipe")):
            try:
                raise exc
            except type(exc):
                # A client that hangs up before sending a request must not
                # print a traceback into the server console.
                server.handle_error(None, ("127.0.0.1", 0))
    assert logs.getvalue() == "", logs.getvalue()


@test
def cli_parser_defaults() -> None:
    from .cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["train", "--preset", "auto"])
    assert args.preset == "auto" and args.tokenizer == "char"
    assert args.tokens_cache is True
    args2 = parser.parse_args(["rag", "ask", "--question", "hi"])
    assert args2.rag_command == "ask" and args2.k == 5
    args3 = parser.parse_args(["serve", "--port", "9000"])
    assert args3.port == 9000 and args3.host == "127.0.0.1"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    console.configure_stdout()
    try:
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    except Exception:
        pass
    selected = TESTS
    if argv:
        wanted = [name.lower() for name in argv]
        selected = [fn for fn in TESTS if any(word in fn.__name__.lower() for word in wanted)]
    failures = []
    started = time.time()
    print(f"mygpt self-test: {len(selected)} tests")
    for fn in selected:
        t0 = time.time()
        try:
            fn()
        except Exception as exc:
            failures.append((fn.__name__, exc))
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        else:
            print(f"ok   {fn.__name__} ({time.time() - t0:.2f}s)")
    elapsed = time.time() - started
    if failures:
        print(f"\n{len(failures)} failed / {len(selected)} tests in {elapsed:.1f}s")
        return 1
    print(f"\nall {len(selected)} tests passed in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
