"""Split a combined ``# FILE:`` corpus into one text file per top-level folder.

``mygpt corpus`` writes documents as::

    # FILE: physics/paper.pdf

    extracted text ...

This helper groups those sections by the first path component so each domain can
be trained separately (``physics.txt``, ``Ai.txt``, ...).  Headers and text are
copied unchanged; only the grouping is new.

Example::

    python examples/split_domains.py --corpus data/corpus/papers.txt \
        --out data/corpus/domains --min-mb 0.5
"""

from __future__ import annotations

import argparse
import os
import re
import sys

HEADER = re.compile(r"^# FILE: (.+?)\s*$")
INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def domain_of(rel: str) -> str:
    rel = rel.replace("\\", "/").strip("/")
    return rel.split("/", 1)[0] if "/" in rel else "root"


def safe_name(name: str) -> str:
    name = INVALID.sub("_", name).strip(" .")
    name = re.sub(r"\s+", " ", name)
    return name[:80] or "root"


def split_corpus(path: str) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    current: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if current is not None and buffer:
            groups.setdefault(current, []).extend(buffer)
        buffer = []

    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            match = HEADER.match(line.rstrip("\r\n"))
            if match:
                flush()
                current = domain_of(match.group(1))
                buffer = [line]
            elif current is not None:
                buffer.append(line)
    flush()
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="combined corpus with # FILE: headers")
    parser.add_argument("--out", required=True, help="output folder for <domain>.txt files")
    parser.add_argument("--min-mb", type=float, default=0.0, help="skip domains smaller than this")
    parser.add_argument("--dry-run", action="store_true", help="print the split without writing")
    args = parser.parse_args()

    if not os.path.isfile(args.corpus):
        raise SystemExit(f"missing corpus: {args.corpus}")
    groups = split_corpus(args.corpus)
    if not groups:
        raise SystemExit("no '# FILE:' sections found; is this a mygpt corpus?")

    if not args.dry_run:
        os.makedirs(args.out, exist_ok=True)
    used: dict[str, int] = {}
    written = 0
    first_target = ""
    for domain in sorted(groups):
        body = "".join(groups[domain])
        chars = len(body)
        if args.min_mb and chars < args.min_mb * 1_000_000:
            continue
        name = safe_name(domain)
        key = name.lower()
        used[key] = used.get(key, 0) + 1
        if used[key] > 1:
            name = f"{name}-{used[key]}"
        docs = sum(1 for line in groups[domain] if HEADER.match(line.rstrip("\r\n")))
        print(f"{name + '.txt':<32} {docs:>4} docs  {chars / 1_000_000:>6.1f} MB")
        if not args.dry_run:
            target = os.path.join(args.out, name + ".txt")
            tmp = target + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(body.lstrip("\n"))
            os.replace(tmp, target)
            first_target = first_target or target
            written += 1

    if not args.dry_run:
        print(f"\nwrote {written} domain file(s) to {os.path.abspath(args.out)}")
        print(f'next: mygpt train --data "{first_target}" --preset auto')
    return 0


if __name__ == "__main__":
    sys.exit(main())
