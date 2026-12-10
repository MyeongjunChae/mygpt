"""Tiny local chat-history store (one JSON file per conversation)."""

from __future__ import annotations

import json
import os
import re
import time
import uuid

from . import paths

CHAT_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def _chat_file(directory: str, cid) -> str:
    if not isinstance(cid, str) or not CHAT_ID_RE.match(cid):
        raise ValueError("invalid conversation id")
    return os.path.join(directory, f"{cid}.json")


def _chat_read(path: str) -> dict:
    with open(path, encoding="utf-8-sig") as fh:
        return json.load(fh)


def _chat_write(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, path)


def chats_save(directory: str, req: dict) -> str:
    if not isinstance(req, dict):
        raise ValueError("request must be an object")
    messages = req.get("messages")
    if not isinstance(messages, list) or len(messages) > 2000:
        raise ValueError("messages must be a list of at most 2000 items")

    clean = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if role == "user":
            clean.append({"role": "user", "text": str(message.get("text", ""))[:20000]})
        elif role == "bot":
            parts = []
            for part in message.get("parts", [])[:20]:
                if not isinstance(part, (list, tuple)) or len(part) < 2:
                    continue
                parts.append([str(part[0])[:20000], bool(part[1])])
            item = {"role": "bot", "parts": parts}
            if message.get("err"):
                item["err"] = True
            clean.append(item)
        else:
            raise ValueError("unknown message role")

    cid = req.get("id") or uuid.uuid4().hex[:12]
    path = _chat_file(directory, cid)
    try:
        old = _chat_read(path) if os.path.exists(path) else {}
    except (OSError, ValueError):
        old = {}
    first = next((m["text"] for m in clean if m["role"] == "user"), "")
    title = old["title"] if old.get("custom_title") else (first.strip().replace("\n", " ")[:30] or "새 대화")
    now = time.time()
    _chat_write(
        path,
        {
            "id": cid,
            "title": title,
            "custom_title": bool(old.get("custom_title")),
            "mode": req.get("mode") if req.get("mode") in ("chat", "cont", "rag") else "chat",
            "history": str(req.get("history", ""))[:20000],
            "messages": clean,
            "created": old.get("created", now),
            "updated": now,
        },
    )
    return cid


def chats_list(directory: str) -> list[dict]:
    out = []
    names = os.listdir(directory) if os.path.isdir(directory) else []
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            chat = _chat_read(os.path.join(directory, name))
            out.append(
                {
                    "id": chat["id"],
                    "title": chat["title"],
                    "mode": chat.get("mode", "chat"),
                    "updated": chat["updated"],
                    "n": len(chat["messages"]),
                }
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(out, key=lambda c: -c["updated"])


def chats_load(directory: str, cid) -> dict | None:
    try:
        path = _chat_file(directory, cid)
        return _chat_read(path) if os.path.exists(path) else None
    except (ValueError, OSError, json.JSONDecodeError):
        return None


def chats_rename(directory: str, cid, title: str) -> bool:
    chat = chats_load(directory, cid)
    if chat is None or not str(title).strip():
        return False
    chat.update(title=str(title).strip()[:60], custom_title=True, updated=time.time())
    try:
        _chat_write(_chat_file(directory, cid), chat)
    except OSError:
        return False
    return True


def chats_delete(directory: str, cid) -> bool:
    try:
        path = _chat_file(directory, cid)
    except ValueError:
        return False
    if not os.path.exists(path):
        return False
    try:
        os.remove(path)
    except OSError:
        return False
    return True


__all__ = ["chats_save", "chats_list", "chats_load", "chats_rename", "chats_delete", "CHAT_ID_RE"]
