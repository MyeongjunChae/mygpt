"""End-to-end demo: train a tiny model, then continue a Korean sentence.

Run from the repository root::

    python examples/quickstart.py
    python examples/quickstart.py --steps 100 --tokens 160

The model is intentionally tiny so the whole loop finishes on a CPU in under a
minute.  Use ``mygpt train --preset auto`` for a real run.
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from mygpt.cli import main  # noqa: E402
from mygpt.paths import CKPT_DIR  # noqa: E402


def run(argv: list[str]) -> None:
    code = main(argv)
    if code:
        raise SystemExit(code)


def main_cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--prompt", default="인공지능은")
    parser.add_argument("--tag", default="quickstart")
    args = parser.parse_args()

    data = os.path.join(ROOT, "examples", "sample.txt")
    if not os.path.isfile(data):
        raise SystemExit(f"missing demo corpus: {data}")

    checkpoint = os.path.abspath(os.path.join(CKPT_DIR, f"{args.tag}.pt"))
    run(
        [
            "train",
            "--data",
            data,
            "--preset",
            "cpu-demo",
            "--steps",
            str(args.steps),
            "--batch-size",
            "8",
            "--block-size",
            "64",
            "--warmup",
            str(max(1, args.steps // 10)),
            "--tokenizer",
            "char",
            "--no-tokens-cache",
            "--tag",
            args.tag,
        ]
    )
    run(
        [
            "sample",
            "--prompt",
            args.prompt,
            "--tokens",
            str(args.tokens),
            "--temp",
            "0.8",
            "--base",
            checkpoint,
        ]
    )
    print(
        "\n다음 단계:\n"
        f"  mygpt sample --base checkpoints/{args.tag}.pt --prompt \"...\" --tokens 200\n"
        f"  mygpt serve        # http://127.0.0.1:8000/\n"
        f"  (체크포인트: {os.path.abspath(CKPT_DIR)})\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
