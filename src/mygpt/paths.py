"""Filesystem locations used by mygpt.

Everything is relative to the current working directory by default, so a
checkout behaves like a self-contained workspace.  Every location can be
overridden with an environment variable, which is handy for tests and for
keeping large corpora on another drive.

The module is intentionally mutable: tests (and embedding applications) may
replace ``paths.CKPT_DIR`` at runtime and all callers pick up the new value
because they access ``paths.CKPT_DIR`` instead of importing the string.
"""

from __future__ import annotations

import os

DATA_DIR = os.environ.get("MYGPT_DATA_DIR", "data")
CKPT_DIR = os.environ.get("MYGPT_CKPT_DIR", "checkpoints")
RAG_DIR = os.environ.get("MYGPT_RAG_DIR", "rag_index")
CHAT_DIR = os.environ.get("MYGPT_CHAT_DIR", "chats")
RM_DIR = os.environ.get("MYGPT_RM_DIR", "reward_models")
CORPUS_DIR = os.environ.get("MYGPT_CORPUS_DIR", os.path.join(DATA_DIR, "corpus"))
LEGACY_CKPT = os.environ.get("MYGPT_LEGACY_CKPT", "one_ckpt.pt")


def ensure_dir(path: str) -> str:
    """Create *path* (and parents) and return it."""
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def data_path(*parts: str) -> str:
    """Join a path under the data directory.

    Absolute paths are rejected so callers cannot escape the workspace by
    accident.  Use ``paths.DATA_DIR`` directly when an absolute path is
    genuinely required.
    """
    for part in parts:
        if os.path.isabs(part):
            raise ValueError(f"absolute path is not allowed here: {part}")
    return os.path.join(DATA_DIR, *parts)
