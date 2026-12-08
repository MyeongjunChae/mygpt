"""Character and byte-pair tokenizers.

Both tokenizers are intentionally small and dependency-free.  The BPE
implementation is a *training* BPE (merges are learned on the supplied text),
not a byte-level GPT-2 encoder.  For very large corpora use the character
tokenizer: BPE training is quadratic-ish in the number of merges and the
Python implementation is best suited to a few hundred thousand characters.

The encoder uses the standard "apply the lowest-ranked merge first" rule with
a linked list and a heap, which is dramatically faster than re-scanning the
whole sequence once per merge (the original implementation's behaviour).
"""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import Counter


def _merge(tokens: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Apply one merge left-to-right (kept for tests and readability)."""
    out: list[int] = []
    i = 0
    while i < len(tokens):
        if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return out


class CharTokenizer:
    """A stable, transparent character vocabulary."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[c] for c in text]
        except KeyError as exc:
            raise ValueError(f"character not in vocabulary: {exc.args[0]!r}") from None

    def decode(self, ids: list[int]) -> str:
        try:
            return "".join(self.itos[i] for i in ids)
        except KeyError as exc:
            raise ValueError(f"token id not in vocabulary: {exc.args[0]!r}") from None

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def state(self) -> dict:
        return {"kind": "char", "chars": self.chars}

    @classmethod
    def from_state(cls, state: dict) -> "CharTokenizer":
        tok = cls.__new__(cls)
        tok.chars = list(state["chars"])
        tok.stoi = {c: i for i, c in enumerate(tok.chars)}
        tok.itos = {i: c for c, i in tok.stoi.items()}
        return tok

    def signature(self) -> str:
        payload = json.dumps(self.state(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _train_merges(tokens: list[int], vocab_size: int, first_new_id: int = 256) -> list[tuple[tuple[int, int], int]]:
    """Learn BPE merges with incremental pair counts and a lazy max-heap."""
    if vocab_size <= first_new_id or len(tokens) < 2:
        return []

    n = len(tokens)
    sym = list(tokens)
    prev = [i - 1 for i in range(n)]
    nxt = list(range(1, n + 1))
    nxt[-1] = -1
    alive = bytearray(b"\x01") * n

    positions: dict[tuple[int, int], set[int]] = {}
    for i in range(n - 1):
        positions.setdefault((sym[i], sym[i + 1]), set()).add(i)

    pair = tuple
    heap = [(-len(pos), p) for p, pos in positions.items() if pos]
    heapq.heapify(heap)
    merges: list[tuple[tuple[int, int], int]] = []
    next_id = first_new_id

    while next_id < vocab_size:
        while heap:
            neg, p = heap[0]
            pos = positions.get(p)
            if pos and len(pos) == -neg:
                break
            heapq.heappop(heap)
        if not heap:
            break

        neg, p = heapq.heappop(heap)
        pos = positions.get(p)
        if not pos or len(pos) != -neg:
            continue
        a, b = p
        merges.append((p, next_id))

        # Snapshot: new adjacent pairs are pushed as they are created, but the
        # occurrences of the pair being merged are exactly the current set.
        for i in list(pos):
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1 or sym[i] != a or sym[j] != b:
                continue
            left = prev[i]
            right = nxt[j]

            if left != -1:
                lp = (sym[left], a)
                st = positions.get(lp)
                if st:
                    st.discard(left)
            st = positions.get((a, b))
            if st:
                st.discard(i)
            if right != -1:
                rp = (b, sym[right])
                st = positions.get(rp)
                if st:
                    st.discard(j)

            sym[i] = next_id
            alive[j] = 0
            nxt[i] = right
            if right != -1:
                prev[right] = i

            if left != -1:
                q = (sym[left], next_id)
                positions.setdefault(q, set()).add(left)
                heapq.heappush(heap, (-len(positions[q]), q))
            if right != -1:
                q = (next_id, sym[right])
                positions.setdefault(q, set()).add(i)
                heapq.heappush(heap, (-len(positions[q]), q))

        positions.pop(p, None)
        next_id += 1

    return merges


class BPETokenizer:
    """A small BPE tokenizer with 0..255 reserved for single characters."""

    def __init__(self, text: str, vocab_size: int = 512, max_train_chars: int | None = 200_000):
        chars = sorted(set(text))
        if len(chars) > 256:
            raise ValueError(
                f"BPE needs <=256 distinct characters, found {len(chars)}; "
                "use the character tokenizer or a byte-level encoder"
            )
        self.char_to_id = {c: i for i, c in enumerate(chars)}
        self.vocab: dict[int, str] = {i: c for c, i in self.char_to_id.items()}
        sample = text if max_train_chars is None else text[: max(1, int(max_train_chars))]
        tokens = [self.char_to_id[c] for c in sample]
        self.merges: list[tuple[tuple[int, int], int]] = _train_merges(tokens, int(vocab_size), 256)
        for pair, new_id in self.merges:
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch not in self.char_to_id:
                raise ValueError(f"character not in vocabulary: {ch!r}")
            ids.append(self.char_to_id[ch])
        if len(ids) < 2 or not self.merges:
            return ids

        rank = {pair: i for i, (pair, _) in enumerate(self.merges)}
        new_id = {pair: out for pair, out in self.merges}
        n = len(ids)
        sym = list(ids)
        prev = [i - 1 for i in range(n)]
        nxt = list(range(1, n + 1))
        nxt[-1] = -1
        alive = bytearray(b"\x01") * n
        heap: list[tuple[int, int]] = []
        for i in range(n - 1):
            r = rank.get((sym[i], sym[i + 1]))
            if r is not None:
                heapq.heappush(heap, (r, i))

        while heap:
            r, i = heapq.heappop(heap)
            if not alive[i]:
                continue
            j = nxt[i]
            if j == -1:
                continue
            pair = (sym[i], sym[j])
            if rank.get(pair) != r:
                continue

            sym[i] = new_id[pair]
            alive[j] = 0
            right = nxt[j]
            nxt[i] = right
            if right != -1:
                prev[right] = i

            left = prev[i]
            if left != -1:
                rr = rank.get((sym[left], sym[i]))
                if rr is not None:
                    heapq.heappush(heap, (rr, left))
            if right != -1:
                rr = rank.get((sym[i], sym[right]))
                if rr is not None:
                    heapq.heappush(heap, (rr, i))

        out = []
        i = 0
        while i != -1:
            out.append(sym[i])
            i = nxt[i]
        return out

    def decode(self, ids: list[int]) -> str:
        try:
            return "".join(self.vocab[i] for i in ids)
        except KeyError as exc:
            raise ValueError(f"token id not in vocabulary: {exc.args[0]!r}") from None

    @property
    def vocab_size(self) -> int:
        return max(self.vocab) + 1 if self.vocab else 0

    def state(self) -> dict:
        return {
            "kind": "bpe",
            "merges": [[list(pair), new_id] for pair, new_id in self.merges],
            "vocab": self.vocab,
            "char_to_id": self.char_to_id,
        }

    @classmethod
    def from_state(cls, state: dict) -> "BPETokenizer":
        tok = cls.__new__(cls)
        tok.merges = [(tuple(pair), int(new_id)) for pair, new_id in state["merges"]]
        tok.vocab = {int(k): v for k, v in state["vocab"].items()}
        tok.char_to_id = dict(state["char_to_id"])
        return tok

    def signature(self) -> str:
        payload = json.dumps(self.state(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def tok_from_state(state: dict):
    kind = state.get("kind")
    if kind == "bpe":
        return BPETokenizer.from_state(state)
    if kind == "char":
        return CharTokenizer.from_state(state)
    raise ValueError(f"unknown tokenizer kind: {kind!r}")


def safe_encode(tok, text: str) -> tuple[list[int], int]:
    """Encode text, replacing unknown characters one-for-one with a fallback.

    Returns ``(ids, n_unknown)``.  Replacing one character with one fallback
    keeps ``decode(ids)`` the same length as *text*, which matters because
    chat code slices the generated text by prompt length.
    """
    known = tok.stoi if hasattr(tok, "stoi") else tok.char_to_id
    if not known:
        raise ValueError("tokenizer has an empty vocabulary")
    fallback = " " if " " in known else next(iter(known))
    unknown = sum(1 for c in text if c not in known)
    cleaned = "".join(c if c in known else fallback for c in text)
    return tok.encode(cleaned), unknown


def counter_stats(text: str, tok) -> dict:
    """Small helper for corpus diagnostics: chars/token compression."""
    ids = safe_encode(tok, text)[0]
    return {
        "chars": len(text),
        "tokens": len(ids),
        "chars_per_token": round(len(text) / max(len(ids), 1), 4),
    }


__all__ = [
    "CharTokenizer",
    "BPETokenizer",
    "tok_from_state",
    "safe_encode",
    "counter_stats",
    "_merge",
    "_train_merges",
]
