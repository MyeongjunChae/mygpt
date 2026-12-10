"""Corpus reading, text extraction and batch construction.

Supported inputs: plain text/code, .docx, .pptx and .pdf (with ``pypdf``).
Broken or encrypted files are skipped with a diagnostic instead of aborting a
whole corpus build -- important when training on a folder of hundreds of
papers.
"""

from __future__ import annotations

import json
import math
import os
import re
import zipfile
from collections import Counter
from typing import Callable, Iterable, Iterator

import numpy as np

from .tokenizers import safe_encode

# Plain text formats are read directly.  Code formats are included because the
# original project supports training on repository text.
TEXT_EXTS = {
    ".txt", ".md", ".rst", ".csv", ".tsv", ".json", ".jsonl", ".log",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml", ".html", ".htm",
}
CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp", ".cc",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".scala", ".sh", ".sql",
    ".css", ".md", ".rst", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini",
}
PLAIN_EXTS = TEXT_EXTS | CODE_EXTS
SUPPORTED_EXTS = PLAIN_EXTS | {".docx", ".pptx", ".pdf"}
RAG_EXTS = SUPPORTED_EXTS

# Repositories often document themselves in files without an extension.
# Only include these when asked explicitly (repository ingest), never for a
# generic folder load: a data folder can contain arbitrary binary files.
NAMED_TEXT_FILES = {
    "readme", "license", "licence", "copying", "notice", "changelog",
    "changes", "authors", "contributors", "todo", "makefile", "dockerfile",
    "rakefile", "gemfile", "procfile", "vagrantfile", "justfile", "brewfile",
    "codeowners", "docker-compose",
}

SKIP_DIRS = {
    ".git", "node_modules", "vendor", "dist", "build", "__pycache__", ".venv", "venv",
    "target", ".idea", ".vscode", "site-packages", "third_party", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", "checkpoints", "reward_models", "rag_index", "chats",
}
SKIP_FILES = {
    "package-lock.json", "yarn.lock", "poetry.lock", "pnpm-lock.yaml", "Cargo.lock",
    "composer.lock", "Pipfile.lock",
}


class UnsupportedFile(ValueError):
    pass


def _read_plain(path: str, max_chars: int | None = None) -> str:
    raw = open(path, "rb").read()
    if b"\x00" in raw[:4096] and not path.lower().endswith((".pdf", ".docx", ".pptx")):
        # A NUL in the first block almost always means a binary artifact.
        if b"\x00" in raw[:512]:
            raise UnsupportedFile("binary file")
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="ignore")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text[:max_chars] if max_chars else text


def _extract_docx(path: str, max_chars: int | None) -> str:
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    paragraphs = []
    for para in xml.split("</w:p>"):
        pieces = re.findall(r"<w:t[^>]*>([^<]*)</w:t>", para)
        if pieces:
            paragraphs.append("".join(pieces))
    text = "\n".join(paragraphs)
    return text[:max_chars] if max_chars else text


def _extract_pptx(path: str, max_chars: int | None) -> str:
    slides = []
    with zipfile.ZipFile(path) as zf:
        names = [
            n for n in zf.namelist()
            if re.match(r"ppt/slides/slide\d+\.xml$", n)
        ]
        names.sort(key=lambda n: int(re.search(r"slide(\d+)", n).group(1)))
        for name in names:
            xml = zf.read(name).decode("utf-8", errors="ignore")
            pieces = re.findall(r"<a:t>([^<]*)</a:t>", xml)
            if pieces:
                slides.append(" ".join(pieces))
    text = "\n".join(slides)
    return text[:max_chars] if max_chars else text


def _extract_pdf(path: str, max_chars: int | None, max_pages: int | None) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise UnsupportedFile(
            "PDF extraction needs pypdf: pip install pypdf (or pip install mygpt[pdf])"
        ) from exc

    try:
        reader = PdfReader(path)
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception as exc:
                raise UnsupportedFile("encrypted PDF") from exc
        pages = reader.pages
        total = len(pages)
        if max_pages:
            total = min(total, int(max_pages))
        parts: list[str] = []
        written = 0
        for i in range(total):
            try:
                page_text = pages[i].extract_text() or ""
            except Exception:
                continue
            if not page_text:
                continue
            page_text = page_text.replace("\x00", "")
            parts.append(page_text)
            written += len(page_text)
            if max_chars and written >= max_chars:
                break
        text = "\n\n".join(parts)
    except UnsupportedFile:
        raise
    except Exception as exc:
        raise UnsupportedFile(f"PDF read failed: {type(exc).__name__}: {exc}") from exc
    return text[:max_chars] if max_chars else text


def extract_text(
    path: str,
    max_chars: int | None = None,
    pdf_pages: int | None = None,
) -> str:
    """Extract text from one file, raising ``UnsupportedFile`` on failure."""
    ext = os.path.splitext(path)[1].lower()
    if ext in PLAIN_EXTS:
        return _read_plain(path, max_chars)
    if ext == ".docx":
        return _extract_docx(path, max_chars)
    if ext == ".pptx":
        return _extract_pptx(path, max_chars)
    if ext == ".pdf":
        return _extract_pdf(path, max_chars, pdf_pages)
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"):
        raise UnsupportedFile(
            "image OCR is not built in; convert the image to text first "
            "(or use an external OCR tool)"
        )
    if ext in (".doc", ".ppt"):
        raise UnsupportedFile("legacy 97-2003 binary formats are not supported; save as .docx/.pptx")
    raise UnsupportedFile(f"unsupported file type: {ext or '(none)'}")


def _wanted_name(name: str, exts: set[str], named: bool) -> bool:
    if os.path.splitext(name)[1].lower() in exts:
        return True
    return named and name.lower() in NAMED_TEXT_FILES


def iter_corpus_files(
    root: str,
    recursive: bool = False,
    exts: set[str] | None = None,
    include_hidden: bool = False,
    named: bool = False,
) -> Iterator[str]:
    exts = exts or SUPPORTED_EXTS
    if os.path.isfile(root):
        if _wanted_name(os.path.basename(root), exts, named):
            yield root
        return
    if not os.path.isdir(root):
        return
    if not recursive:
        for name in sorted(os.listdir(root)):
            path = os.path.join(root, name)
            if os.path.isfile(path) and _wanted_name(name, exts, named):
                yield path
        return
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = sorted(
            d for d in dirs
            if d not in SKIP_DIRS and (include_hidden or not d.startswith("."))
            and not os.path.islink(os.path.join(dirpath, d))
        )
        for name in sorted(files):
            if not include_hidden and name.startswith("."):
                continue
            if name in SKIP_FILES or name.endswith((".min.js", ".min.css")):
                continue
            path = os.path.join(dirpath, name)
            if os.path.islink(path):
                continue
            if _wanted_name(name, exts, named):
                yield path


def load_corpus(
    path: str,
    recursive: bool = False,
    max_file_chars: int | None = None,
    pdf_pages: int | None = None,
    on_error: Callable[[str, Exception], None] | None = None,
) -> str:
    """Load every supported file under *path* and join it with blank lines."""
    if os.path.isfile(path):
        return extract_text(path, max_file_chars, pdf_pages)
    if not os.path.isdir(path):
        raise FileNotFoundError(path)

    parts: list[str] = []
    for file_path in iter_corpus_files(path, recursive=recursive):
        try:
            text = extract_text(file_path, max_file_chars, pdf_pages)
        except (OSError, UnsupportedFile, ValueError) as exc:
            if on_error is not None:
                on_error(file_path, exc)
            continue
        if text.strip():
            parts.append(text)
    if not parts:
        raise ValueError(f"no readable text found under {path!r}")
    return "\n\n".join(parts)


def normalize_text(text: str, *, collapse_blank_lines: bool = True) -> str:
    """Normalise line endings/control characters and trim runs of blanks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    if collapse_blank_lines:
        text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def drop_repeated_lines(text: str, max_repeats: int = 4) -> str:
    """Remove PDF headers/footers and page numbers repeated on many pages."""
    lines = text.split("\n")
    if len(lines) < 20:
        return text
    normalized = [line.strip() for line in lines]
    counts = Counter(line for line in normalized if line)
    kept = []
    for line, key in zip(lines, normalized):
        if key and counts[key] > max_repeats:
            # Keep a repeated line only if it looks like real content (long
            # sentence), not a page header or a bare page number.
            if len(key) < 80:
                continue
        if re.fullmatch(r"\s*\d{1,4}\s*", line):
            continue
        kept.append(line)
    return "\n".join(kept)


def get_batch(data, block_size: int, batch_size: int, rng=None):
    """Sample a (x, y) batch from an array-like token store.

    ``data`` can be a NumPy array, a memory-mapped array or any object with
    ``len`` and slicing.  Only the requested batch is materialised, which
    keeps RAM flat when the corpus is much larger than the model.
    """
    import torch

    n = len(data)
    if n <= block_size:
        raise ValueError(
            f"corpus has {n} tokens but block_size is {block_size}; "
            "add more text or reduce --block-size"
        )
    if rng is None:
        rng = np.random
    if hasattr(rng, "integers"):
        ix = rng.integers(0, n - block_size, size=batch_size)
    else:
        ix = rng.randint(0, n - block_size, size=batch_size)
    x = np.empty((batch_size, block_size), dtype=np.int64)
    y = np.empty((batch_size, block_size), dtype=np.int64)
    for row, i in enumerate(ix):
        i = int(i)
        x[row] = data[i : i + block_size]
        y[row] = data[i + 1 : i + 1 + block_size]
    return torch.from_numpy(x), torch.from_numpy(y)


def tokenize_text(tok, text: str, chunk_chars: int = 4_000_000, verbose: bool = False) -> np.ndarray:
    """Tokenize text into an int32 array, chunking very large inputs.

    Character tokenization is exact across chunks.  BPE merges do not cross a
    chunk boundary, which is a negligible quality difference for multi-
    megabyte corpora and avoids building a multi-gigabyte Python list.
    """
    if len(text) <= chunk_chars:
        return np.asarray(tok.encode(text), dtype=np.int32)
    pieces: list[np.ndarray] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            cut = text.rfind("\n", start + chunk_chars // 2, end)
            if cut != -1:
                end = cut + 1
        pieces.append(np.asarray(tok.encode(text[start:end]), dtype=np.int32))
        start = end
        if verbose:
            print(f"  tokenized {start:,}/{len(text):,} chars", flush=True)
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int32)


def save_tokens(path: str, ids: np.ndarray) -> None:
    """Save a token array atomically; ``np.load(..., mmap_mode='r')`` reads it."""
    tmp = path + ".tmp.npy"
    np.save(tmp, np.asarray(ids, dtype=np.int32))
    os.replace(tmp, path)


def load_tokens(path: str, mmap: bool = True) -> np.ndarray:
    return np.load(path, mmap_mode="r" if mmap else None)


def build_sft_stream(pairs, tok):
    ids: list[int] = []
    mask: list[int] = []
    for prompt, response in pairs:
        a, _ = safe_encode(tok, f"Q: {prompt}\nA: ")
        b, _ = safe_encode(tok, f"{response}\n\n")
        ids += a + b
        mask += [0] * len(a) + [1] * len(b)
    return np.asarray(ids, dtype=np.int64), np.asarray(mask, dtype=np.int8)


def get_sft_batch(ids, mask, block: int, batch: int, rng=None):
    import torch

    if len(ids) < 2:
        raise ValueError("SFT stream is empty")
    block = min(block, len(ids) - 2)
    if block < 1:
        raise ValueError("SFT stream is too short")
    rng = rng or np.random
    if hasattr(rng, "integers"):
        ix = rng.integers(0, len(ids) - block - 1, size=batch)
    else:
        ix = rng.randint(0, len(ids) - block - 1, size=batch)
    x = np.stack([ids[i : i + block] for i in ix]).astype(np.int64, copy=False)
    y = np.stack([ids[i + 1 : i + 1 + block] for i in ix]).astype(np.int64, copy=True)
    m = np.stack([mask[i + 1 : i + 1 + block] for i in ix])
    y[m == 0] = -100
    return torch.from_numpy(x), torch.from_numpy(y)


def sft_loss_on(model, ids, mask, block, batch, n: int = 10):
    import torch

    with torch.no_grad():
        losses = [model(*get_sft_batch(ids, mask, block, batch))[1].item() for _ in range(n)]
    return float(np.mean(losses))


def load_pairs(path: str) -> list[tuple[str, str]]:
    """Read (prompt, response) pairs from JSONL or blank-line separated Q/A text."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        text = fh.read()
    pairs: list[tuple[str, str]] = []
    stripped = text.lstrip()
    if path.lower().endswith((".jsonl", ".json")) or stripped.startswith(("{", "[")):
        rows = None
        if stripped.startswith("["):
            try:
                rows = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: invalid JSON: {exc}") from exc
            if not isinstance(rows, list):
                raise ValueError(f"{path}: expected a JSON array of objects")
        if rows is not None:
            for index, row in enumerate(rows, 1):
                if not isinstance(row, dict):
                    raise ValueError(f"{path}: item {index} is not an object")
                prompt = row.get("prompt", row.get("question", row.get("q", row.get("instruction"))))
                response = row.get("response", row.get("answer", row.get("a", row.get("output"))))
                if prompt is not None and response is not None:
                    pairs.append((str(prompt), str(response)))
            return pairs
        for lineno, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object")
            prompt = row.get("prompt", row.get("question", row.get("q", row.get("instruction"))))
            response = row.get("response", row.get("answer", row.get("a", row.get("output"))))
            if prompt is not None and response is not None:
                pairs.append((str(prompt), str(response)))
        return pairs

    pattern = re.compile(
        r"\s*(?:Q|질문)\s*[:：]\s*(.*?)\n\s*(?:A|답변|답)\s*[:：]\s*(.*?)(?=\n\s*\n|\Z)",
        re.S,
    )
    for match in pattern.finditer(text):
        prompt, response = match.group(1).strip(), match.group(2).strip()
        if response:
            pairs.append((prompt, response))
    return pairs


def load_prefs(path: str) -> list[tuple[str, str, str]]:
    prefs: list[tuple[str, str, str]] = []
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            try:
                prefs.append((str(row["prompt"]), str(row["chosen"]), str(row["rejected"])))
            except KeyError as exc:
                raise ValueError(f"{path}:{lineno}: missing key {exc.args[0]!r}") from exc
    if not prefs:
        raise ValueError(f"{path}: no preference pairs")
    return prefs


def pair_seq(tok, prompt: str, response: str, block: int):
    p, _ = safe_encode(tok, f"Q: {prompt}\nA: ")
    r, _ = safe_encode(tok, f"{response}\n\n")
    ids = (p + r)[: block + 1]
    x = ids[:-1]
    y = [ids[j + 1] if j + 1 >= len(p) else -100 for j in range(len(ids) - 1)]
    return x, y


def full_seq(tok, prompt: str, response: str, block: int) -> list[int]:
    return (safe_encode(tok, f"Q: {prompt}\nA: ")[0] + safe_encode(tok, f"{response}\n\n")[0])[:block]


def collate(seqs, pad_target: int = -100):
    import torch

    if not seqs:
        raise ValueError("cannot collate an empty batch")
    width = max(len(x) for x, _ in seqs)
    if width < 1:
        raise ValueError("empty sequences in batch")
    X = torch.zeros(len(seqs), width, dtype=torch.long)
    Y = torch.full((len(seqs), width), pad_target, dtype=torch.long)
    for i, (x, y) in enumerate(seqs):
        X[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        Y[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    return X, Y


def pad_batch(seqs: list[list[int]]):
    import torch

    if not seqs:
        raise ValueError("empty batch")
    seqs = [s for s in seqs if s]
    if not seqs:
        raise ValueError("all sequences are empty")
    X = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
    for i, seq in enumerate(seqs):
        X[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return X, torch.tensor([len(s) for s in seqs], dtype=torch.long)


def completion_len(tok, new_ids: list[int], stop: str = "\n\n") -> tuple[int, str]:
    text = ""
    for i, token in enumerate(new_ids):
        text += tok.decode([token])
        j = text.find(stop)
        if j != -1:
            return i + 1, text[:j]
    return len(new_ids), text


def detect_license(root: str) -> str:
    hints = [
        ("AGPL", "AGPL(강한 카피레프트)"),
        ("LGPL", "LGPL(약한 카피레프트)"),
        ("GNU GENERAL PUBLIC", "GPL(카피레프트)"),
        ("MOZILLA PUBLIC", "MPL"),
        ("APACHE LICENSE", "Apache-2.0"),
        ("MIT LICENSE", "MIT"),
        ("PERMISSION IS HEREBY GRANTED, FREE OF CHARGE", "MIT"),
        ("BSD", "BSD"),
        ("UNLICENSE", "Unlicense/퍼블릭도메인"),
    ]
    if not os.path.isdir(root):
        return "라이선스 파일 없음 — 재사용 권한이 불명확"
    for name in sorted(os.listdir(root)):
        if name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "UNLICENSE")):
            path = os.path.join(root, name)
            try:
                head = open(path, encoding="utf-8-sig", errors="ignore").read(4000).upper()
            except OSError:
                continue
            for key, label in hints:
                if key in head:
                    return label
            return "라이선스 파일 있음(종류 불명)"
    return "라이선스 파일 없음 — 재사용 권한이 불명확"


def collect_repo_text(
    root: str,
    max_chars: int = 20_000_000,
    ascii_only: bool = True,
    max_file: int = 200_000,
) -> tuple[str, dict]:
    parts: list[str] = []
    total = 0
    stats: dict = {"files": 0, "skipped": 0}
    for path in iter_corpus_files(root, recursive=True, exts=CODE_EXTS, named=True):
        try:
            if os.path.getsize(path) > max_file:
                stats["skipped"] += 1
                continue
            raw = open(path, "rb").read()
            if b"\x00" in raw:
                stats["skipped"] += 1
                continue
            text = raw.decode("utf-8-sig", errors="ignore").replace("\r\n", "\n")
        except OSError:
            stats["skipped"] += 1
            continue
        if ascii_only:
            text = text.encode("ascii", "replace").decode("ascii")
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        chunk = f"# FILE: {rel}\n{text.rstrip()}\n\n"
        if total + len(chunk) > max_chars:
            stats["truncated"] = True
            break
        parts.append(chunk)
        total += len(chunk)
        stats["files"] += 1
        ext = os.path.splitext(path)[1].lower() or "(no ext)"
        stats[ext] = stats.get(ext, 0) + len(chunk)
    return "".join(parts), stats


__all__ = [
    "TEXT_EXTS",
    "CODE_EXTS",
    "PLAIN_EXTS",
    "SUPPORTED_EXTS",
    "RAG_EXTS",
    "NAMED_TEXT_FILES",
    "SKIP_DIRS",
    "SKIP_FILES",
    "UnsupportedFile",
    "extract_text",
    "iter_corpus_files",
    "load_corpus",
    "normalize_text",
    "drop_repeated_lines",
    "get_batch",
    "tokenize_text",
    "save_tokens",
    "load_tokens",
    "build_sft_stream",
    "get_sft_batch",
    "sft_loss_on",
    "load_pairs",
    "load_prefs",
    "pair_seq",
    "full_seq",
    "collate",
    "pad_batch",
    "completion_len",
    "detect_license",
    "collect_repo_text",
]
