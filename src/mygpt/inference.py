"""Small inference helpers shared by the CLI and the web UI."""

from __future__ import annotations

import os

import torch

from .checkpoints import load_all, load_checkpoint
from .console import say
from .hardware import hw_profile
from .tokenizers import safe_encode

# Explicit --base checkpoints are cached too: a terminal chat reuses the same
# path for every turn, and reloading a model per turn is needlessly slow.
_EXPLICIT_CACHE: dict = {}


def _load_explicit(checkpoint: str):
    path = os.path.normpath(checkpoint)
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _EXPLICIT_CACHE:
        hw = hw_profile()
        model, tok, _meta, _cfg = load_checkpoint(path, hw["device"])
        _EXPLICIT_CACHE.clear()
        _EXPLICIT_CACHE[key] = (model, tok)
    return _EXPLICIT_CACHE[key]


def do_generate(
    prompt: str,
    tokens: int,
    temp: float,
    top_k: int | None,
    seed: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    checkpoint: str | None = None,
) -> str:
    if checkpoint:
        model, tok = _load_explicit(checkpoint)
    else:
        model, tok = load_all()
    if seed is not None:
        torch.manual_seed(seed)
    device = next(model.parameters()).device
    ids, unknown = safe_encode(tok, prompt)
    if unknown:
        say(f"note: replaced {unknown} character(s) missing from the vocabulary with spaces")
    if not ids:
        ids = [next(iter(tok.stoi.values()))] if hasattr(tok, "stoi") else [next(iter(tok.char_to_id.values()))]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=tokens,
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    return tok.decode(out[0].tolist())


def chat_reply(
    history: str,
    tokens: int,
    temp: float,
    top_k: int | None,
    ai_tag: str = "A:",
    next_q_tag: str = "Q:",
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
    checkpoint: str | None = None,
) -> tuple[str, str]:
    """Continue a ``Q:/A:`` transcript and return (new_history, reply)."""
    text = do_generate(
        history,
        tokens,
        temp,
        top_k,
        seed=seed,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        checkpoint=checkpoint,
    )
    reply = text[len(history) :]
    for marker in (f"\n{next_q_tag}", f"\n{ai_tag}", "\n\n"):
        index = reply.find(marker)
        if index != -1:
            reply = reply[:index]
    reply = reply.strip()
    return history + reply + "\n\n", reply


def ask(question: str, tokens: int = 200, temp: float = 0.8, top_k: int = 40) -> str:
    _, reply = chat_reply(f"Q: {question}\nA: ", tokens, temp, top_k)
    return reply


__all__ = ["do_generate", "chat_reply", "ask"]
