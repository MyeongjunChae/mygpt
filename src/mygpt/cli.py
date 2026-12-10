"""Command line interface for mygpt.

Run ``mygpt --help`` for the full command list.  Every command is a thin
wrapper: the heavy lifting lives in the modules so the same code powers the
CLI, the web UI and the tests.
"""

from __future__ import annotations

import argparse
import os
import sys

from . import console, paths
from .config import PRESETS, human_params, param_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mygpt",
        description="Readable GPT: train, fine-tune, retrieve and serve locally.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version="mygpt 0.2.0")
    sub = parser.add_subparsers(dest="command", required=True)

    # -- inspection ------------------------------------------------------
    sub.add_parser("models", help="list model presets and parameter counts")

    p_fit = sub.add_parser("fit", help="show which presets fit this machine")
    p_fit.add_argument("--vocab-size", type=int, default=65)
    p_fit.add_argument("--block-size", type=int, default=256)
    p_fit.add_argument("--batch-size", type=int, default=8)
    p_fit.add_argument("--device", default=None)
    p_fit.set_defaults(func=cmd_fit)

    p_doctor = sub.add_parser("doctor", help="print environment and dependency diagnostics")
    p_doctor.set_defaults(func=cmd_doctor)

    # -- pretraining -----------------------------------------------------
    p_train = add_train_args(sub.add_parser("train", help="train a model on text"))
    p_train.set_defaults(func=cmd_train)

    # -- inference -------------------------------------------------------
    p_sample = sub.add_parser("sample", help="generate a continuation")
    p_sample.add_argument("--prompt", required=True)
    p_sample.add_argument("--tokens", type=int, default=200)
    p_sample.add_argument("--temp", type=float, default=0.8)
    p_sample.add_argument("--top-k", type=int, default=40)
    p_sample.add_argument("--top-p", type=float, default=None)
    p_sample.add_argument("--repetition-penalty", type=float, default=1.0)
    p_sample.add_argument("--seed", type=int, default=None)
    p_sample.add_argument("--base", default=None, help="specific checkpoint path")
    p_sample.set_defaults(func=cmd_sample)

    p_chat = sub.add_parser("chat", help="interactive Q:/A: chat in the terminal")
    p_chat.add_argument("--tokens", type=int, default=200)
    p_chat.add_argument("--temp", type=float, default=0.8)
    p_chat.add_argument("--top-k", type=int, default=40)
    p_chat.add_argument("--base", default=None, help="specific checkpoint path")
    p_chat.set_defaults(func=cmd_chat)

    p_serve = sub.add_parser("serve", help="start the local web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--no-browser", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    # -- post-training ---------------------------------------------------
    p_sft = sub.add_parser("sft", help="supervised fine-tuning on Q/A pairs")
    add_base(p_sft)
    p_sft.add_argument("--data", required=True, help="JSONL or Q:/A: block file")
    p_sft.add_argument("--steps", type=int, default=200)
    p_sft.add_argument("--batch-size", type=int, default=16)
    p_sft.add_argument("--lr", type=float, default=3e-4)
    p_sft.add_argument("--seed", type=int, default=42)
    p_sft.set_defaults(func=cmd_sft)

    p_dpo = sub.add_parser("dpo", help="direct preference optimisation")
    add_base(p_dpo)
    p_dpo.add_argument("--prefs", required=True, help="JSONL with prompt/chosen/rejected")
    p_dpo.add_argument("--steps", type=int, default=100)
    p_dpo.add_argument("--batch-size", type=int, default=8)
    p_dpo.add_argument("--beta", type=float, default=0.1)
    p_dpo.add_argument("--lr", type=float, default=2e-5)
    p_dpo.add_argument("--seed", type=int, default=42)
    p_dpo.set_defaults(func=cmd_dpo)

    p_rm = sub.add_parser("rm", help="train a reward model on preference pairs")
    add_base(p_rm)
    p_rm.add_argument("--prefs", required=True)
    p_rm.add_argument("--steps", type=int, default=200)
    p_rm.add_argument("--batch-size", type=int, default=8)
    p_rm.add_argument("--lr", type=float, default=1e-4)
    p_rm.add_argument("--seed", type=int, default=42)
    p_rm.set_defaults(func=cmd_rm)

    p_rl = sub.add_parser("rl", help="GRPO reinforcement learning")
    add_base(p_rl)
    p_rl.add_argument("--prompts", required=True, help="one prompt per line")
    p_rl.add_argument(
        "--reward",
        required=True,
        help="match:<regex>, chars:<set>, or rm:<reward-model.pt>",
    )
    p_rl.add_argument("--steps", type=int, default=50)
    p_rl.add_argument("--group", type=int, default=8)
    p_rl.add_argument("--per-step", type=int, default=4)
    p_rl.add_argument("--max-new", type=int, default=48)
    p_rl.add_argument("--lr", type=float, default=1e-5)
    p_rl.add_argument("--beta", type=float, default=0.02)
    p_rl.add_argument("--seed", type=int, default=42)
    p_rl.set_defaults(func=cmd_rl)

    p_extend = sub.add_parser("extend", help="extend a modern model's context with YaRN")
    add_base(p_extend)
    p_extend.add_argument("--ctx", type=int, required=True)
    p_extend.set_defaults(func=cmd_extend)

    p_scale = sub.add_parser("scale", help="small scaling-law experiment")
    p_scale.add_argument("--data", required=True)
    p_scale.add_argument("--steps", type=int, default=50)
    p_scale.add_argument("--batch-size", type=int, default=8)
    p_scale.add_argument("--block-size", type=int, default=128)
    p_scale.set_defaults(func=cmd_scale)

    # -- corpora ---------------------------------------------------------
    p_rag = sub.add_parser("rag", help="build and query a local BM25 index")
    rag_sub = p_rag.add_subparsers(dest="rag_command", required=True)

    p_rag_build = rag_sub.add_parser("build", help="build an index")
    p_rag_build.add_argument("--name", default="docs")
    p_rag_build.add_argument("--source", nargs="+", default=["__all__"])
    p_rag_build.add_argument("--size", type=int, default=700)
    p_rag_build.add_argument("--overlap", type=int, default=120)
    p_rag_build.add_argument("--pdf-pages", type=int, default=0)
    p_rag_build.add_argument("--max-file-chars", type=int, default=0)
    p_rag_build.set_defaults(func=cmd_rag_build)

    p_rag_ask = rag_sub.add_parser("ask", help="search an index")
    p_rag_ask.add_argument("--name", default="docs")
    p_rag_ask.add_argument("--question", required=True)
    p_rag_ask.add_argument("--k", type=int, default=5)
    p_rag_ask.add_argument("--generate", action="store_true", help="also let the model read the top hit")
    p_rag_ask.add_argument("--tokens", type=int, default=160)
    p_rag_ask.add_argument("--temp", type=float, default=0.7)
    p_rag_ask.set_defaults(func=cmd_rag_ask)

    p_rag_list = rag_sub.add_parser("list", help="list indexes")
    p_rag_list.set_defaults(func=cmd_rag_list)

    p_corpus = sub.add_parser(
        "corpus",
        help="extract text from large/messy folders (PDF, docx, pptx, text)",
    )
    p_corpus.add_argument("--source", nargs="+", required=True, help="files or folders")
    p_corpus.add_argument("--out", default=None, help="output .txt (or folder with --split)")
    p_corpus.add_argument("--split", action="store_true", help="one text file per document")
    p_corpus.add_argument("--workers", type=int, default=1, help="parallel extractors (0 = all cores)")
    p_corpus.add_argument("--max-files", type=int, default=0)
    p_corpus.add_argument("--max-mb", type=float, default=0, help="cap output size in MB")
    p_corpus.add_argument("--max-chars-per-file", type=int, default=0)
    p_corpus.add_argument("--pdf-pages", type=int, default=0, help="pages per PDF (0 = all)")
    p_corpus.add_argument("--min-chars", type=int, default=80)
    p_corpus.add_argument("--min-alpha-ratio", type=float, default=0.15)
    p_corpus.add_argument("--no-dedupe", action="store_true")
    p_corpus.add_argument("--no-clean", action="store_true")
    p_corpus.add_argument("--resume", action="store_true", help="cache extracted text")
    p_corpus.add_argument("--include", nargs="+", default=None)
    p_corpus.add_argument("--exclude", nargs="+", default=None)
    p_corpus.add_argument("--dry-run", action="store_true", help="analyse only; write nothing")
    p_corpus.set_defaults(func=cmd_corpus)

    # -- GitHub ingest ---------------------------------------------------
    p_ingest = sub.add_parser("ingest", help="clone a public repository as training text")
    p_ingest.add_argument("--url", required=True)
    p_ingest.add_argument("--max-mb", type=float, default=20)
    p_ingest.add_argument("--allow-host", action="append", default=[])
    p_ingest.add_argument("--keep-unicode", action="store_true")
    p_ingest.set_defaults(func=cmd_ingest)

    # -- self test -------------------------------------------------------
    p_test = sub.add_parser("selftest", help="run the built-in test suite")
    p_test.set_defaults(func=cmd_selftest)

    return parser


def add_base(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base", default=None, help="checkpoint path (default: auto)")
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--device", default=None)


def add_train_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--data", default=paths.DATA_DIR, help="text file or folder")
    parser.add_argument("--preset", default="auto", help="preset name, 'auto', or leave for custom")
    parser.add_argument("--arch", default="modern", choices=["modern", "gpt2"])
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=256)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-kv-head", type=int, default=0)
    parser.add_argument("--n-expert", type=int, default=0)
    parser.add_argument("--n-expert-used", type=int, default=2)
    parser.add_argument("--ffn-hidden", type=int, default=0)
    parser.add_argument("--n-mtp", type=int, default=0)
    parser.add_argument("--attn", default="gqa", choices=["gqa", "mla"])
    parser.add_argument("--kv-rank", type=int, default=0)
    parser.add_argument("--rope-dim", type=int, default=0)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--qk-norm", dest="qk_norm", action="store_true", default=True)
    parser.add_argument("--no-qk-norm", dest="qk_norm", action="store_false")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--no-data-cap", action="store_true")
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--max-file-chars", type=int, default=None)
    parser.add_argument("--pdf-pages", type=int, default=None)
    parser.add_argument("--tokenizer", default="char", choices=["char", "bpe"])
    parser.add_argument("--bpe-vocab", type=int, default=512)
    parser.add_argument("--bpe-max-chars", type=int, default=200_000)
    parser.add_argument("--tokens-cache", dest="tokens_cache", action="store_true", default=True)
    parser.add_argument("--no-tokens-cache", dest="tokens_cache", action="store_false")
    return parser


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_train(args) -> int:
    from .train import train

    out = train(args)
    console.say(f"checkpoint: {out}")
    return 0


def cmd_sample(args) -> int:
    from .inference import do_generate

    print(
        do_generate(
            args.prompt,
            args.tokens,
            args.temp,
            args.top_k,
            seed=args.seed,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            checkpoint=args.base,
        )
    )
    return 0


def cmd_chat(args) -> int:
    from .inference import chat_reply

    console.say("Q:/A: 대화 — /reset 로 초기화, /quit 로 종료")
    history = ""
    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question in ("/quit", "/exit", "/q"):
            return 0
        if question == "/reset":
            history = ""
            console.say("대화 기록을 지웠습니다")
            continue
        try:
            history, reply = chat_reply(
                history + f"Q: {question}\nA: ",
                args.tokens,
                args.temp,
                args.top_k,
                checkpoint=args.base,
            )
        except (SystemExit, ValueError) as exc:
            console.say(f"오류: {exc}")
            return 1
        print(f"A: {reply}\n")


def cmd_serve(args) -> int:
    from .web import serve

    serve(args.host, args.port, open_browser=not args.no_browser)
    return 0


def cmd_sft(args) -> int:
    from .posttrain import run_sft

    run_sft(args)
    return 0


def cmd_dpo(args) -> int:
    from .posttrain import run_dpo

    run_dpo(args)
    return 0


def cmd_rm(args) -> int:
    from .posttrain import run_rm

    run_rm(args)
    return 0


def cmd_rl(args) -> int:
    from .posttrain import run_rl

    run_rl(args)
    return 0


def cmd_extend(args) -> int:
    from .posttrain import run_extend

    run_extend(args)
    return 0


def cmd_scale(args) -> int:
    from .posttrain import run_scale

    run_scale(args)
    return 0


def cmd_rag_build(args) -> int:
    from .rag import rag_build, rag_sources

    sources: list[str] = []
    for item in args.source:
        if os.path.exists(item):
            # Direct paths (including the big PDF folder) work without copying
            # them into data/ first.
            found = [item]
        else:
            found = rag_sources(item)
        sources.extend(found)
        for path in found:
            console.say(f"source: {path}")
    summary = rag_build(
        sources,
        args.name,
        size=args.size,
        overlap=args.overlap,
        pdf_pages=args.pdf_pages or None,
        max_file_chars=args.max_file_chars or None,
        progress=console.say,
        data_dir=next((p for p in args.source if os.path.isdir(p)), None),
    )
    console.say(
        f"index '{summary['name']}': {summary['docs']} documents, "
        f"{summary['chunks']} passages, {summary['chars']:,} chars"
    )
    if summary["skipped"]:
        console.say(f"skipped {len(summary['skipped'])} files")
    console.say(f"ask: mygpt rag ask --name {args.name} --question \"...\"")
    return 0


def cmd_rag_ask(args) -> int:
    from .rag import run_rag_ask

    run_rag_ask(args)
    return 0


def cmd_rag_list(args) -> int:
    from .rag import rag_list

    names = rag_list()
    if not names:
        console.say("저장된 색인이 없습니다 — mygpt rag build --name docs")
        return 0
    for name in names:
        print(name)
    return 0


def cmd_corpus(args) -> int:
    from .corpus import build_corpus, summary_line

    out = args.out
    if not args.dry_run and out is None:
        if args.split:
            out = paths.CORPUS_DIR
        else:
            out = os.path.join(paths.CORPUS_DIR, "corpus.txt")
    workers = args.workers or (os.cpu_count() or 1)
    if args.dry_run:
        out = None

    summary = build_corpus(
        args.source,
        out,
        workers=workers,
        max_files=args.max_files,
        max_mb=args.max_mb,
        max_chars_per_file=args.max_chars_per_file,
        pdf_pages=args.pdf_pages,
        min_chars=args.min_chars,
        min_alpha_ratio=args.min_alpha_ratio,
        dedupe=not args.no_dedupe,
        clean=not args.no_clean,
        split=args.split,
        resume=args.resume,
        include=args.include,
        exclude=args.exclude,
        progress=console.say,
    )
    console.say(summary_line(summary))
    problems = [row for row in summary["files"] if row.get("status") == "error"]
    for row in problems[:5]:
        console.say(f"  error: {row.get('path')}: {row.get('error')}")
    if args.dry_run:
        console.say("dry run: 아무 파일도 쓰지 않았습니다")
        return 0
    if summary.get("manifest"):
        console.say(f"manifest: {summary['manifest']}")
    if out and not args.split:
        console.say(f"corpus: {out}")
        console.say(
            f"next: mygpt train --data \"{out}\" --preset auto "
            f"--tokenizer char --block-size 256"
        )
    elif out:
        console.say(f"corpus files: {out}")
        console.say(f"next: mygpt train --data \"{out}\" --preset auto --recursive")
    return 0


def cmd_ingest(args) -> int:
    from .ingest import run_ingest

    run_ingest(args)
    return 0


def cmd_models(parser) -> int:
    rows = sorted(PRESETS.items(), key=lambda kv: param_count(kv[1]))
    width = max(len(name) for name, _ in rows)
    print(f"{'preset'.ljust(width)}  {'params':>9}  {'arch':<7}  context")
    for name, cfg in rows:
        print(
            f"{name.ljust(width)}  {human_params(param_count(cfg)):>9}  "
            f"{cfg.arch:<7}  {cfg.block_size}"
        )
    return 0


def cmd_fit(args) -> int:
    from .hardware import fit_table, hw_profile

    hw = hw_profile(args.device)
    console.say(f"{hw['name']} | available {hw['mem_bytes'] / 1e9:.1f} GB | device {hw['device']}")
    print(f"{'preset':<12} {'params':>9} {'train':>9} {'infer':>9}  fits")
    for row in fit_table(args.vocab_size, args.block_size, args.batch_size, hw):
        fits = []
        if row["train_ok"]:
            fits.append("train")
        if row["infer_ok"]:
            fits.append("serve")
        print(
            f"{row['name']:<12} {human_params(row['params']):>9} "
            f"{row['train_bytes'] / 1e9:9.1f} {row['infer_bytes'] / 1e9:9.1f}  "
            f"{', '.join(fits) or '-'}"
        )
    console.say("estimate only: reduce --batch-size or use --grad-accum if a run swaps")
    return 0


def cmd_doctor(args) -> int:
    import numpy

    from .hardware import auto_fit, hw_profile

    console.say(f"python: {sys.version.split()[0]} ({sys.executable})")
    try:
        import torch

        console.say(f"torch: {torch.__version__} | cuda: {torch.cuda.is_available()} | threads: {torch.get_num_threads()}")
    except Exception as exc:  # pragma: no cover - torch is a hard dependency
        console.say(f"torch: MISSING ({exc})")
    console.say(f"numpy: {numpy.__version__}")
    try:
        import pypdf

        console.say(f"pypdf: {pypdf.__version__} (PDF corpus/RAG ready)")
    except ImportError:
        console.say("pypdf: MISSING — pip install pypdf (needed for PDF extraction)")
    hw = hw_profile(args.device if hasattr(args, "device") else None)
    console.say(f"device: {hw['device']} | {hw['name']} | available {hw['mem_bytes'] / 1e9:.1f} GB")
    for label, path in (
        ("data", paths.DATA_DIR),
        ("checkpoints", paths.CKPT_DIR),
        ("rag", paths.RAG_DIR),
        ("chats", paths.CHAT_DIR),
        ("corpus", paths.CORPUS_DIR),
    ):
        exists = "yes" if os.path.isdir(path) else "no"
        console.say(f"{label:<12} {os.path.abspath(path)} (exists: {exists})")
    auto = auto_fit(hw, 512, 256, 8, mode="train")
    console.say(f"auto-fit suggestion: {auto[0]} ({param_count(auto[1]) / 1e6:.1f}M params)")
    return 0


def cmd_selftest(args) -> int:
    from ._selftest import main as run_selftest

    return run_selftest()


def main(argv: list[str] | None = None) -> int:
    console.configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "models":
        return cmd_models(parser)
    func = getattr(args, "func", None)
    if func is None:  # pragma: no cover - argparse enforces a subcommand
        parser.print_help()
        return 2
    try:
        return int(func(args) or 0)
    except KeyboardInterrupt:
        console.say("중단되었습니다")
        return 130
    except SystemExit as exc:
        if isinstance(exc.code, str):
            console.say(exc.code)
            return 1
        return int(exc.code or 0)
    except (OSError, ValueError) as exc:
        console.say(f"오류: {exc}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
