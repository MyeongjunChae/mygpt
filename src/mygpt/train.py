"""Pretraining loop with AMP, gradient accumulation and checkpoints."""

from __future__ import annotations

import math
import os
import re
import time
from contextlib import nullcontext

import numpy as np
import torch

from . import paths
from .checkpoints import save_checkpoint
from .config import GPTConfig, PRESETS, param_count
from .console import say
from .data import get_batch, load_corpus, load_tokens, save_tokens, tokenize_text
from .hardware import auto_fit, configure_torch, hw_profile, train_bytes
from .model import GPT
from .tokenizers import BPETokenizer, CharTokenizer


def _arg(args, name, default=None):
    return getattr(args, name, default)


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, device: str):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    kwargs = {}
    if device.startswith("cuda"):
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, **kwargs)


def make_scheduler(optimizer, steps: int, warmup: int):
    warmup = max(0, min(warmup, max(1, steps // 10)))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / max(warmup, 1)
        progress = (step - warmup) / max(steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate(model: GPT, data, block_size: int, batch_size: int, device: str, n_batches: int = 20):
    if data is None or len(data) <= block_size:
        return None
    was_training = model.training
    model.eval()
    losses = []
    rng = np.random.default_rng(1234)
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = get_batch(data, block_size, batch_size, rng=rng)
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            if loss is not None and torch.isfinite(loss):
                losses.append(float(loss.item()))
    if was_training:
        model.train()
    return float(np.mean(losses)) if losses else None


def _build_config(args, vocab_size: int, n_tokens: int, hw: dict):
    block = int(_arg(args, "block_size", 256))
    dropout = float(_arg(args, "dropout", 0.1))
    preset = _arg(args, "preset", None)
    if preset == "auto":
        name, cfg, fits = auto_fit(
            hw,
            vocab_size,
            block,
            int(_arg(args, "batch_size", 32)),
            n_tokens=n_tokens,
            mode="train",
            data_cap=not bool(_arg(args, "no_data_cap", False)),
        )
        cfg = cfg.copy(dropout=dropout)
        say(f"auto-fit: {name} ({param_count(cfg) / 1e6:.1f}M params)" + ("" if fits else " — memory warning"))
        return cfg
    if preset:
        if preset not in PRESETS:
            raise SystemExit(f"unknown preset: {preset} (see `mygpt models`)")
        cfg = PRESETS[preset].copy(vocab_size=vocab_size, block_size=block, dropout=dropout)
        return cfg

    n_head = int(_arg(args, "n_head", 8))
    n_embd = int(_arg(args, "n_embd", 256))
    arch = _arg(args, "arch", "modern")
    n_kv = int(_arg(args, "n_kv_head", 0) or (n_head // 2 if n_head % 2 == 0 else 0))
    n_expert = int(_arg(args, "n_expert", 0))
    return GPTConfig(
        vocab_size=vocab_size,
        block_size=block,
        n_layer=int(_arg(args, "n_layer", 4)),
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        arch=arch,
        n_kv_head=n_kv,
        n_expert=n_expert,
        n_expert_used=int(_arg(args, "n_expert_used", 2)),
        n_shared_expert=1 if n_expert else 0,
        ffn_hidden=int(_arg(args, "ffn_hidden", 0)),
        attn=_arg(args, "attn", "gqa"),
        n_mtp=int(_arg(args, "n_mtp", 0)),
        qk_norm=bool(_arg(args, "qk_norm", True)),
        rope_theta=float(_arg(args, "rope_theta", 10000.0)),
        kv_rank=int(_arg(args, "kv_rank", 0)),
        rope_dim=int(_arg(args, "rope_dim", 0)),
    )


def _tokens_for(args, tok, text: str) -> np.ndarray:
    cache_enabled = bool(_arg(args, "tokens_cache", False))
    data_path = _arg(args, "data", "")
    if cache_enabled and os.path.isfile(str(data_path)):
        sig = tok.signature()
        max_chars = int(_arg(args, "max_file_chars", 0) or 0)
        pages = int(_arg(args, "pdf_pages", 0) or 0)
        # Extraction limits change the text without changing the file mtime, so
        # they must be part of the cache name (otherwise PDFs can reuse tokens
        # produced with a different page/character limit).
        cache = f"{data_path}.{sig}.c{max_chars}.p{pages}.tokens.npy"
        try:
            if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(data_path):
                arr = load_tokens(cache, mmap=True)
                say(f"token cache: {cache} ({len(arr):,} tokens, memmapped)")
                return arr
        except (OSError, ValueError):
            pass
        ids = tokenize_text(tok, text, verbose=True)
        try:
            save_tokens(cache, ids)
            say(f"token cache saved: {cache}")
        except OSError as exc:
            say(f"token cache could not be saved: {exc}")
        return ids
    return tokenize_text(tok, text, verbose=True)


def train(args, ckpt_dir: str | None = None) -> str:
    """Run pretraining and return the final checkpoint path."""
    seed = int(_arg(args, "seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    data_path = str(_arg(args, "data"))
    errors: list[tuple[str, str]] = []

    def on_error(path: str, exc: Exception) -> None:
        errors.append((path, str(exc)))
        if len(errors) <= 5:
            say(f"skip: {os.path.basename(path)} ({type(exc).__name__}: {exc})")

    text = load_corpus(
        data_path,
        recursive=bool(_arg(args, "recursive", False)),
        max_file_chars=_arg(args, "max_file_chars", None),
        pdf_pages=_arg(args, "pdf_pages", None),
        on_error=on_error,
    )
    if not text.strip():
        raise SystemExit(f"no text found in {data_path}")
    say(f"data: {data_path} ({len(text):,} chars)" + (f", skipped {len(errors)} files" if errors else ""))

    tokenizer_kind = _arg(args, "tokenizer", "char")
    if tokenizer_kind == "bpe":
        t0 = time.time()
        vocab = int(_arg(args, "bpe_vocab", 512))
        max_chars = _arg(args, "bpe_max_chars", 200_000)
        if len(text) > 10_000_000:
            say(
                "warning: BPE on a very large corpus is slow; the merge trainer "
                f"uses the first {max_chars:,} characters. Use --tokenizer char for scale."
            )
        tok = BPETokenizer(text, vocab_size=vocab, max_train_chars=max_chars)
        say(f"BPE trained: vocab {tok.vocab_size} ({time.time() - t0:.0f}s)")
    else:
        tok = CharTokenizer(text)
    tokens = _tokens_for(args, tok, text)
    say(
        f"tokens: {len(tokens):,}, vocab {tok.vocab_size} "
        f"(compression {len(text) / max(len(tokens), 1):.2f} chars/token)"
    )

    block = int(_arg(args, "block_size", 256))
    if len(tokens) <= block + 1:
        raise SystemExit(
            f"corpus is too small for block_size={block} "
            f"({len(tokens)} tokens); add data or lower --block-size"
        )
    train_data, val_data = tokens, None
    if len(tokens) > 10 * block:
        cut = int(len(tokens) * 0.9)
        train_data, val_data = tokens[:cut], tokens[cut:]
        if len(val_data) > 2_000_000:
            val_data = val_data[:2_000_000]

    hw = hw_profile(_arg(args, "device", None))
    device = hw["device"]
    configure_torch(device)
    say(f"hardware: {hw['name']} | available {hw['mem_bytes'] / 1e9:.1f} GB | device {device}")

    config = _build_config(args, tok.vocab_size, len(train_data), hw)
    need = train_bytes(config, hw, int(_arg(args, "batch_size", 32)))
    if need > hw["mem_bytes"]:
        say(
            f"warning: estimated training memory {need / 1e9:.1f} GB > "
            f"available {hw['mem_bytes'] / 1e9:.1f} GB; reduce --batch-size or use --grad-accum"
        )

    model = GPT(config).to(device)
    if bool(_arg(args, "compile", False)):
        try:
            model = torch.compile(model)
            say("torch.compile enabled")
        except Exception as exc:
            say(f"torch.compile unavailable: {type(exc).__name__}: {exc}")
    n_params = model.num_params()
    say(f"model: {config.arch} | non-embedding params {n_params / 1e6:.2f}M | device {device}")
    if device.startswith("cuda"):
        say(f"gpu: {torch.cuda.get_device_name(0)}")

    steps = int(_arg(args, "steps", 3000))
    if steps <= 0:
        raise SystemExit("--steps must be positive")
    batch_size = int(_arg(args, "batch_size", 32))
    grad_accum = max(1, int(_arg(args, "grad_accum", 1)))
    opt = make_optimizer(model, float(_arg(args, "lr", 1e-3)), float(_arg(args, "weight_decay", 0.1)), device)
    scheduler = make_scheduler(opt, steps, int(_arg(args, "warmup", 100)))

    amp_mode = str(_arg(args, "amp", "auto")).lower()
    amp_enabled = device.startswith("cuda") and amp_mode != "off"
    amp_dtype = torch.float16
    if amp_enabled and amp_mode in ("auto", "bf16") and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    if amp_enabled and amp_mode == "fp16":
        amp_dtype = torch.float16
    use_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    autocast = (
        torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled)
        if device.startswith("cuda")
        else nullcontext()
    )

    tag = _arg(args, "tag", None) or f"{config.arch}-{param_count(config) / 1e6:.1f}M-{tokenizer_kind}"
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(tag)).strip(".-") or "model"
    out_dir = ckpt_dir or _arg(args, "ckpt_dir", None) or paths.CKPT_DIR
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{tag}.pt")

    def checkpoint(train_loss: float, final: bool) -> None:
        npc = None
        val_loss = evaluate(model, val_data, config.block_size, batch_size, device)
        if val_loss is not None:
            npc = val_loss * len(tokens) / len(text)
            say(f"val loss {val_loss:.4f} ({npc:.4f} nats/char)")
        raw_model = getattr(model, "_orig_mod", model)
        save_checkpoint(
            raw_model,
            tok,
            out_path,
            {
                "stage": "pretrain",
                "nats_per_char": npc,
                "params": param_count(config, non_embedding=False),
                "train_loss": float(train_loss),
                "time": time.time(),
                "tokens_seen": (step + 1) * batch_size * grad_accum * config.block_size,
                "steps": step + 1,
                "corpus": os.path.abspath(data_path),
            },
        )
        if final:
            say(f"saved: {out_path} (loss {train_loss:.3f}, {time.time() - t0:.0f}s)")

    model.train()
    t0 = time.time()
    save_every = int(_arg(args, "save_every", 0) or 0)
    rng = np.random.default_rng(seed)
    last_loss = float("nan")
    step = 0

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss_value = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_data, config.block_size, batch_size, rng=rng)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast:
                _, loss = model(x, y)
                if loss is None:
                    raise RuntimeError("model returned no loss")
                loss = loss / grad_accum
            scaler.scale(loss).backward()
            loss_value += float(loss.item())

        if not math.isfinite(loss_value):
            say(f"step {step:4d} | non-finite loss — skipping update")
            opt.zero_grad(set_to_none=True)
            scheduler.step()
            continue

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        scheduler.step()
        last_loss = loss_value

        if step % 250 == 0 or step == steps - 1 or (steps > 250 and step % 50 == 0):
            say(
                f"step {step:4d} | loss {loss_value:.4f} | lr {scheduler.get_last_lr()[0]:.1e} "
                f"| {time.time() - t0:6.0f}s"
            )
        if save_every and (step + 1) % save_every == 0 and step + 1 < steps:
            checkpoint(loss_value, final=False)

    checkpoint(last_loss, final=True)
    return out_path


__all__ = ["train", "evaluate", "make_optimizer", "make_scheduler"]
