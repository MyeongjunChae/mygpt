"""A small, dependency-free BM25 retrieval index.

This is deliberately not a vector database: it runs on a laptop, has no
network access, and is easy to inspect.  It is the right first tool for the
"hundreds of PDFs" case -- retrieval gives grounded answers immediately while
a tiny model is still learning to speak.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from array import array
from collections import Counter

import numpy as np

from . import paths
from .console import say
from .data import RAG_EXTS, SKIP_DIRS, extract_text, iter_corpus_files

_FILE_MARK = re.compile(r"^# FILE: (.+)$", re.M)
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def rag_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for word in re.findall(r"[A-Za-z0-9_]+", text):
        tokens.append(word.lower())
        parts = [p.lower() for p in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", word)]
        if len(parts) > 1:
            tokens.extend(parts)
    for run in re.findall(r"[가-힣]+", text):
        tokens.extend([run] if len(run) == 1 else [run[i : i + 2] for i in range(len(run) - 1)])
    return tokens


def rag_chunks(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    text = text.strip()
    if not text:
        return []
    size = max(100, int(size))
    overlap = max(0, min(int(overlap), size // 2))
    out: list[str] = []
    i = 0
    while i < len(text):
        j = min(i + size, len(text))
        if j < len(text):
            floor = i + size // 2
            cut = max(text.rfind("\n", floor, j), text.rfind(". ", floor, j))
            if cut != -1:
                j = cut + 1
        piece = text[i:j].strip()
        if piece:
            out.append(piece)
        if j >= len(text):
            break
        i = max(j - overlap, i + 1)
    return out


def _doc_identity(path: str, data_dir: str | None = None) -> str:
    root = data_dir or paths.DATA_DIR
    try:
        rel = os.path.relpath(path, root)
        if rel.startswith(".."):
            rel = os.path.basename(path)
    except ValueError:
        rel = os.path.basename(path)
    return rel.replace(os.sep, "/")


def rag_collect(
    paths_: list[str],
    data_dir: str | None = None,
    max_file_chars: int | None = None,
    pdf_pages: int | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:
    docs: list[tuple[str, str]] = []
    skipped: list[str] = []

    def add(src: str, text: str) -> None:
        marks = list(_FILE_MARK.finditer(text))
        if not marks:
            docs.append((src, text))
            return
        for a, b in zip(marks, marks[1:] + [None]):
            piece = text[a.end() : b.start() if b else len(text)]
            docs.append((f"{src}::{a.group(1)}", piece))

    files: list[str] = []
    for path in paths_:
        if os.path.isdir(path):
            files.extend(iter_corpus_files(path, recursive=True, exts=RAG_EXTS))
        elif os.path.isfile(path):
            files.append(path)
        else:
            skipped.append(path)

    for file_path in files:
        try:
            text = extract_text(file_path, max_file_chars, pdf_pages)
        except Exception:
            skipped.append(file_path)
            continue
        if not text.strip():
            skipped.append(file_path)
            continue
        add(_doc_identity(file_path, data_dir), text)
    return docs, skipped


def rag_build(
    paths_: list[str],
    name: str,
    rag_dir: str | None = None,
    size: int = 700,
    overlap: int = 120,
    max_file_chars: int | None = None,
    pdf_pages: int | None = None,
    progress=None,
    data_dir: str | None = None,
) -> dict:
    if not _NAME_RE.match(str(name)):
        raise ValueError("index name must be 1-40 chars of A-Z, a-z, 0-9, _, -")
    docs, skipped = rag_collect(
        paths_,
        data_dir=data_dir,
        max_file_chars=max_file_chars,
        pdf_pages=pdf_pages,
    )
    if progress:
        progress(f"extracted {len(docs)} documents")
    chunks = [{"src": src, "text": c} for src, text in docs for c in rag_chunks(text, size, overlap)]
    if not chunks:
        raise ValueError("nothing to index (supported: " + ", ".join(sorted(RAG_EXTS)) + ")")
    directory = rag_dir or paths.RAG_DIR
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{name}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump({"name": name, "built": time.time(), "chunks": chunks}, fh, ensure_ascii=False)
    os.replace(tmp, path)
    n_docs = len(docs)
    del docs
    if progress:
        progress("building BM25 index (one-time, cached next to the JSON) ...")
    index = RagIndex(chunks)
    try:
        index.save(_bm25_path(path))
    except OSError:
        pass
    return {
        "name": name,
        "docs": n_docs,
        "chunks": len(chunks),
        "chars": sum(len(c["text"]) for c in chunks),
        "terms": index.stats()["terms"],
        "skipped": skipped,
    }


class RagIndex:
    """BM25 index backed by compact NumPy arrays.

    The original version kept a Python list of ``(chunk_id, count)`` tuples for
    every term.  On a 35MB corpus that is millions of objects and takes over a
    minute to rebuild on every process start.  The arrays below make the cached
    index load in a second while keeping the same BM25 scoring.
    """

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._build()

    def _build(self) -> None:
        postings: dict[str, array] = {}
        doc_len = np.empty(len(self.chunks), dtype=np.int32)
        for i, chunk in enumerate(self.chunks):
            counts = Counter(rag_tokens(chunk["text"]) + rag_tokens(chunk["src"]))
            doc_len[i] = sum(counts.values())
            for token, count in counts.items():
                flat = postings.get(token)
                if flat is None:
                    flat = array("i")
                    postings[token] = flat
                flat.append(i)
                flat.append(count)
        self.terms = sorted(postings)
        self.term_to_id = {term: i for i, term in enumerate(self.terms)}
        self.indptr = np.zeros(len(self.terms) + 1, dtype=np.int64)
        total = sum(len(flat) // 2 for flat in postings.values())
        self.indices = np.empty(total, dtype=np.int32)
        self.counts = np.empty(total, dtype=np.int32)
        pos = 0
        for j, term in enumerate(self.terms):
            flat = postings[term]
            n = len(flat) // 2
            self.indptr[j] = pos
            if n:
                raw = np.frombuffer(flat, dtype=np.intc)
                self.indices[pos : pos + n] = raw[0::2]
                self.counts[pos : pos + n] = raw[1::2]
            pos += n
        self.indptr[-1] = pos
        self.doc_len = doc_len
        self.avg = float(doc_len.mean()) if len(doc_len) else 0.0

    @classmethod
    def from_file(cls, chunks: list[dict], path: str) -> "RagIndex":
        with np.load(path, allow_pickle=False) as data:
            version = int(data["version"][0]) if "version" in data else 0
            if version != 2:
                raise ValueError("stale BM25 cache format")
            index = cls.__new__(cls)
            index.chunks = chunks
            blob = data["terms"].tobytes().decode("utf-8")
            index.terms = blob.split("\n") if blob else []
            index.term_to_id = {term: i for i, term in enumerate(index.terms)}
            index.indptr = data["indptr"].astype(np.int64, copy=False)
            index.indices = data["indices"].astype(np.int32, copy=False)
            index.counts = data["counts"].astype(np.int32, copy=False)
            index.doc_len = data["doc_len"].astype(np.int32, copy=False)
            index.avg = float(data["avg"][0])
            return index

    def save(self, path: str) -> None:
        tmp = path + ".tmp.npz"
        blob = "\n".join(self.terms).encode("utf-8")
        np.savez(
            tmp,
            version=np.array([2], dtype=np.int8),
            terms=np.frombuffer(blob, dtype=np.uint8),
            indptr=self.indptr,
            indices=self.indices,
            counts=self.counts,
            doc_len=self.doc_len,
            avg=np.array([self.avg], dtype=np.float64),
        )
        os.replace(tmp, path)

    def search(self, query: str, k: int = 5, k1: float = 1.5, b: float = 0.75):
        n_docs = len(self.chunks)
        scores: dict[int, float] = {}
        if not n_docs or not self.avg:
            return []
        for token in set(rag_tokens(query)):
            j = self.term_to_id.get(token)
            if j is None:
                continue
            start = int(self.indptr[j])
            end = int(self.indptr[j + 1])
            df = end - start
            if not df:
                continue
            idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            ids = self.indices[start:end]
            tfs = self.counts[start:end].astype(np.float32)
            denom = tfs + k1 * (1 - b + b * self.doc_len[ids] / self.avg)
            contrib = idf * tfs * (k1 + 1) / denom
            for cid, score in zip(ids.tolist(), contrib.tolist()):
                scores[cid] = scores.get(cid, 0.0) + score
        if not scores:
            return []
        top = sorted(scores.items(), key=lambda kv: -kv[1])[: max(1, min(int(k), 50))]
        return [(score, self.chunks[i]) for i, score in top]

    def stats(self) -> dict:
        return {
            "chunks": len(self.chunks),
            "terms": len(self.terms),
            "avg_len": round(self.avg, 1),
        }


def _bm25_path(index_path: str) -> str:
    return index_path + ".bm25.npz"


_RAG_CACHE: dict = {}


def rag_clear_cache() -> None:
    """Drop in-process indexes (useful after replacing an index on disk)."""

    _RAG_CACHE.clear()


def rag_load(name: str, rag_dir: str | None = None) -> RagIndex:
    if not _NAME_RE.match(str(name)):
        raise ValueError("invalid index name")
    directory = rag_dir or paths.RAG_DIR
    path = os.path.join(directory, f"{name}.json")
    if not os.path.exists(path):
        raise ValueError(f"index {name!r} does not exist — build it first")
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _RAG_CACHE:
        with open(path, encoding="utf-8") as fh:
            chunks = json.load(fh)["chunks"]
        cache_path = _bm25_path(path)
        index = None
        if os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(path):
            try:
                index = RagIndex.from_file(chunks, cache_path)
            except Exception:
                index = None
        if index is None:
            index = RagIndex(chunks)
            try:
                index.save(cache_path)
            except OSError:
                pass
        _RAG_CACHE[key] = index
    return _RAG_CACHE[key]


def rag_list(rag_dir: str | None = None) -> list[str]:
    directory = rag_dir or paths.RAG_DIR
    if not os.path.isdir(directory):
        return []
    return sorted(name[:-5] for name in os.listdir(directory) if name.endswith(".json"))


def rag_sources(source: str, data_dir: str | None = None) -> list[str]:
    directory = data_dir or paths.DATA_DIR

    def ok(path: str) -> bool:
        return os.path.isfile(path) and os.path.splitext(path)[1].lower() in RAG_EXTS

    if source == "__all__":
        if not os.path.isdir(directory):
            return []
        return [
            os.path.join(directory, name)
            for name in sorted(os.listdir(directory))
            if ok(os.path.join(directory, name)) and not name.startswith("chat_log")
        ]
    if source == "__github__":
        github = os.path.join(directory, "github")
        if not os.path.isdir(github):
            return []
        return [os.path.join(github, name) for name in sorted(os.listdir(github)) if name.endswith(".txt")]
    if source == "__corpus__":
        corpus = os.path.join(directory, "corpus")
        if not os.path.isdir(corpus):
            return []
        return [os.path.join(corpus, name) for name in sorted(os.listdir(corpus)) if name.endswith(".txt")]

    name = os.path.basename(str(source))
    path = os.path.join(directory, name)
    if not ok(path):
        raise ValueError(f"source not found: {source!r}")
    return [path]


def rag_snippet(text: str, query: str, width: int = 420) -> str:
    if len(text) <= width:
        return text
    low = text.lower()
    words = [word for word in rag_tokens(query) if len(word) >= 2]
    hits = [low.find(word) for word in words if low.find(word) >= 0]
    start = max(0, (min(hits) if hits else 0) - width // 4)
    end = min(len(text), start + width)
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


def rag_query_hint(question: str) -> str | None:
    """Explain the most common no-result cause for Korean users.

    BM25 matches surface forms.  A Korean question against an English-only
    corpus has no shared tokens, so the useful advice is to search in the
    corpus language rather than to silently return nothing.
    """

    if re.search(r"[가-힣]", str(question)):
        return "코퍼스가 영어라면 영어 키워드로 다시 검색해 보세요. 예: quantum entanglement"
    return None


def rag_prompt(context: str, question: str, block_size: int, reserve: int) -> str:
    tail = f"Q: {question}\nA: "
    budget = block_size - reserve - len(tail) - 8
    if budget <= 0:
        return tail
    return context[:budget] + "\n\n" + tail


def run_rag_ask(args) -> None:
    index = rag_load(args.name)
    results = index.search(args.question, args.k)
    if not results:
        say("no matching passage")
        hint = rag_query_hint(args.question)
        if hint:
            say(hint)
        return
    for i, (score, chunk) in enumerate(results, 1):
        print(f"[{i}] {chunk['src']}  (score {score:.2f})\n{rag_snippet(chunk['text'], args.question)}\n")
    if getattr(args, "generate", False):
        from .inference import chat_reply
        from .checkpoints import load_all

        model, _ = load_all()
        prompt = rag_prompt(results[0][1]["text"], args.question, model.config.block_size, args.tokens)
        _, reply = chat_reply(prompt, args.tokens, args.temp, 40)
        print("— model reading the top passage (small models can be wrong) —\n" + reply)


__all__ = [
    "rag_tokens",
    "rag_chunks",
    "rag_collect",
    "rag_build",
    "RagIndex",
    "rag_load",
    "rag_list",
    "rag_sources",
    "rag_snippet",
    "rag_prompt",
    "rag_query_hint",
    "rag_clear_cache",
    "run_rag_ask",
]
