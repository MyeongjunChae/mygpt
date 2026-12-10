"""Build a training corpus from large, messy folders (PDFs included).

Why this exists
---------------
A folder of 400 papers is 2 GB of PDF but only a few hundred MB of text, and
a chunk of that is page headers, references and scanned images.  This module
walks arbitrary folders, extracts text, removes obvious junk, deduplicates
exact copies, optionally caches each document, and writes one corpus file (or
one file per document) with a manifest you can inspect.

It is intentionally streaming: only one batch of documents is in memory at a
time, so a multi-gigabyte folder does not require multi-gigabyte RAM.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from typing import Callable, Iterable

from .data import (
    SUPPORTED_EXTS,
    UnsupportedFile,
    drop_repeated_lines,
    extract_text,
    iter_corpus_files,
    normalize_text,
)

TEXT_LIKE = {".pdf", ".docx", ".pptx"}
DEFAULT_EXTS = sorted(SUPPORTED_EXTS)


@dataclass
class FileResult:
    path: str
    rel: str
    ext: str
    status: str
    chars: int = 0
    error: str = ""
    sha256: str = ""
    seconds: float = 0.0


def _quality_ok(text: str, ext: str, min_chars: int, min_alpha_ratio: float) -> tuple[bool, str]:
    if len(text.strip()) < min_chars:
        return False, f"too short ({len(text.strip())} chars)"
    if ext in TEXT_LIKE:
        visible = [c for c in text if not c.isspace()]
        if visible:
            good = sum(c.isalpha() or c.isdigit() for c in visible)
            ratio = good / len(visible)
            if ratio < min_alpha_ratio:
                return False, f"low text ratio ({ratio:.2f})"
        if text.count("\ufffd") > max(20, len(text) * 0.05):
            return False, "too many replacement characters"
    return True, ""


def _cache_key(path: str, stat: os.stat_result, max_chars: int, pdf_pages: int, clean: bool) -> str:
    payload = f"{os.path.abspath(path)}|{stat.st_size}|{stat.st_mtime_ns}|{max_chars}|{pdf_pages}|{clean}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_job(job: dict) -> dict:
    path = job["path"]
    started = time.time()
    if "cached_text" in job:
        return {"path": path, "text": job["cached_text"], "error": "", "seconds": 0.0}
    try:
        text = extract_text(path, job["max_chars"] or None, job["pdf_pages"] or None)
        text = normalize_text(text)
        if job["clean"] and path.lower().endswith(".pdf"):
            text = normalize_text(drop_repeated_lines(text))
        result = {
            "path": path,
            "text": text,
            "error": "",
            "seconds": time.time() - started,
        }
    except (OSError, UnsupportedFile, ValueError) as exc:
        result = {
            "path": path,
            "text": "",
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": time.time() - started,
        }
    except Exception as exc:  # pypdf can raise almost anything on malformed files
        result = {
            "path": path,
            "text": "",
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": time.time() - started,
        }

    if job.get("cache_dir") and not result["error"]:
        key = job["cache_key"]
        cache_path = os.path.join(job["cache_dir"], key + ".txt")
        try:
            os.makedirs(job["cache_dir"], exist_ok=True)
            tmp = cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(result["text"])
            os.replace(tmp, cache_path)
        except OSError:
            pass
    return result


def _slug(rel: str, width: int = 80) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", rel.replace(os.sep, "__")).strip("-._")
    return (slug[:width] or "doc") + "-" + hashlib.sha1(rel.encode("utf-8")).hexdigest()[:8]


def build_corpus(
    sources: list[str],
    out: str | None,
    *,
    exts: Iterable[str] | None = None,
    recursive: bool = True,
    workers: int = 1,
    max_files: int = 0,
    max_mb: float = 0,
    max_chars_per_file: int = 0,
    pdf_pages: int = 0,
    min_chars: int = 80,
    min_alpha_ratio: float = 0.15,
    dedupe: bool = True,
    clean: bool = True,
    split: bool = False,
    resume: bool = False,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Extract *sources* into *out* and return a summary/manifest."""
    if not sources:
        raise ValueError("no sources")
    exts_set = {e if e.startswith(".") else "." + e for e in (exts or DEFAULT_EXTS)}
    workers = max(1, int(workers))
    max_chars_total = int(max_mb * 1_000_000) if max_mb and max_mb > 0 else 0
    ignored_paths = set()
    if out:
        ignored_paths.add(os.path.abspath(out))
        ignored_paths.add(os.path.abspath(out + ".manifest.json"))

    files: list[str] = []
    for source in sources:
        if os.path.isfile(source):
            if os.path.splitext(source)[1].lower() in exts_set:
                files.append(source)
        elif os.path.isdir(source):
            files.extend(iter_corpus_files(source, recursive=recursive, exts=exts_set))
        else:
            raise FileNotFoundError(source)
    files = [f for f in dict.fromkeys(files) if os.path.abspath(f) not in ignored_paths]

    def selected(path: str) -> bool:
        rel = os.path.basename(path)
        if include and not any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(path, pat) for pat in include):
            return False
        if exclude and any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(path, pat) for pat in exclude):
            return False
        return True

    files = [f for f in files if selected(f)]
    files.sort()
    if max_files and max_files > 0:
        files = files[:max_files]
    if not files:
        raise ValueError("no files matched the selected extensions/filters")

    out_dir = None
    combined = None
    if out and split:
        out_dir = out
        os.makedirs(out_dir, exist_ok=True)
    elif out:
        if os.path.isdir(out):
            raise ValueError("--out is a directory; pass --split to write one file per document")
        parent = os.path.dirname(out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        combined = open(out, "w", encoding="utf-8")

    cache_dir = None
    if resume and out:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(out)) or ".", ".corpus-cache")
        os.makedirs(cache_dir, exist_ok=True)

    started = time.time()
    total_chars = 0
    stats: dict = {
        "files": len(files),
        "ok": 0,
        "skipped": 0,
        "duplicates": 0,
        "errors": 0,
        "chars": 0,
        "by_ext": {},
        "truncated": False,
    }
    entries: list[dict] = []
    seen_hashes: set[str] = set()

    def handle(result: dict, rel: str, ext: str, size: int, mtime: float) -> None:
        nonlocal total_chars
        text = result["text"]
        entry = {
            "path": rel,
            "ext": ext,
            "bytes": size,
            "mtime": mtime,
            "chars": len(text),
            "status": "ok",
            "error": result.get("error", ""),
            "seconds": round(result.get("seconds", 0.0), 3),
        }
        if result.get("error"):
            entry["status"] = "error"
            stats["errors"] += 1
            entries.append(entry)
            return
        ok, reason = _quality_ok(text, ext, min_chars, min_alpha_ratio)
        if not ok:
            entry["status"] = "skipped"
            entry["error"] = reason
            stats["skipped"] += 1
            entries.append(entry)
            return
        if dedupe:
            digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
            if digest in seen_hashes:
                entry["status"] = "duplicate"
                stats["duplicates"] += 1
                entries.append(entry)
                return
            seen_hashes.add(digest)
            entry["sha256"] = digest
        if max_chars_total and total_chars + len(text) > max_chars_total:
            room = max_chars_total - total_chars
            if room <= 0:
                stats["truncated"] = True
                return
            text = text[:room]
            entry["truncated"] = True
            stats["truncated"] = True

        if split and out_dir:
            path = os.path.join(out_dir, _slug(rel) + ".txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(f"# FILE: {rel}\n\n{text}\n")
            entry["output"] = os.path.relpath(path, out_dir)
        elif combined is not None:
            combined.write(f"\n\n# FILE: {rel}\n\n{text}\n")
        total_chars += len(text)
        stats["ok"] += 1
        stats["chars"] = total_chars
        stats["by_ext"][ext] = stats["by_ext"].get(ext, 0) + len(text)
        entry["chars"] = len(text)
        entries.append(entry)

    jobs: list[dict] = []
    metas: dict[str, tuple[str, str, int, float]] = {}
    for path in files:
        try:
            size = os.path.getsize(path)
            mtime = os.path.getmtime(path)
        except OSError as exc:
            stats["errors"] += 1
            entries.append({"path": path, "status": "error", "error": str(exc)})
            continue
        rel = path
        base = next((s for s in sources if os.path.isdir(s) and os.path.abspath(path).startswith(os.path.abspath(s) + os.sep)), None)
        if base:
            rel = os.path.relpath(path, base)
        rel = rel.replace(os.sep, "/")
        ext = os.path.splitext(path)[1].lower()
        metas[path] = (rel, ext, size, mtime)
        cache_key = ""
        if cache_dir:
            cache_key = _cache_key(path, os.stat(path), max_chars_per_file, pdf_pages, clean)
            cache_path = os.path.join(cache_dir, cache_key + ".txt")
            if os.path.exists(cache_path):
                try:
                    text = open(cache_path, encoding="utf-8").read()
                    jobs.append(
                        {
                            "path": path,
                            "max_chars": max_chars_per_file,
                            "pdf_pages": pdf_pages,
                            "clean": clean,
                            "cache_dir": cache_dir,
                            "cache_key": cache_key,
                            "cached_text": text,
                        }
                    )
                    continue
                except OSError:
                    pass
        jobs.append(
            {
                "path": path,
                "max_chars": max_chars_per_file,
                "pdf_pages": pdf_pages,
                "clean": clean,
                "cache_dir": cache_dir,
                "cache_key": cache_key,
            }
        )

    done = 0

    def consume(results: Iterable[dict]) -> None:
        nonlocal done
        for result in results:
            done += 1
            rel, ext, size, mtime = metas[result["path"]]
            handle(result, rel, ext, size, mtime)
            if progress and (done % 10 == 0 or done == len(jobs)):
                progress(f"[{done}/{len(jobs)}] {rel}")
            if max_chars_total and total_chars >= max_chars_total:
                stats["truncated"] = True

    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            consume([_extract_job(job)])
            if stats["truncated"]:
                break
    else:
        batch_size = max(workers * 2, 4)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(jobs), batch_size):
                batch = jobs[start : start + batch_size]
                for result in pool.map(_extract_job, batch):
                    consume([result])
                if stats["truncated"]:
                    break

    if combined is not None:
        combined.close()

    elapsed = time.time() - started
    summary = {
        "out": out,
        "split": split,
        "sources": sources,
        "started": started,
        "elapsed": round(elapsed, 1),
        "settings": {
            "exts": sorted(exts_set),
            "workers": workers,
            "max_mb": max_mb,
            "max_chars_per_file": max_chars_per_file,
            "pdf_pages": pdf_pages,
            "min_chars": min_chars,
            "min_alpha_ratio": min_alpha_ratio,
            "dedupe": dedupe,
            "clean": clean,
        },
        "stats": stats,
        "files": entries,
    }
    if out:
        manifest = out + ".manifest.json"
        os.makedirs(os.path.dirname(manifest) or ".", exist_ok=True)
        tmp = manifest + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, manifest)
        summary["manifest"] = manifest
    return summary


def summary_line(summary: dict) -> str:
    stats = summary["stats"]
    ext = ", ".join(
        f"{name} {chars / 1_000_000:.1f}MB"
        for name, chars in sorted(stats.get("by_ext", {}).items(), key=lambda kv: -kv[1])[:5]
    )
    return (
        f"files {stats['files']} | ok {stats['ok']} | skipped {stats['skipped']} | "
        f"duplicates {stats['duplicates']} | errors {stats['errors']} | "
        f"text {stats['chars'] / 1_000_000:.1f}MB" + (f" | {ext}" if ext else "")
    )


__all__ = ["build_corpus", "summary_line", "FileResult", "DEFAULT_EXTS"]
