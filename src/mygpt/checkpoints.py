"""Checkpoint saving/loading, fast scanning and serving selection.

Each ``.pt`` file gets a tiny ``.json`` sidecar containing its config and
metadata.  Scanning hundreds of checkpoints then costs milliseconds instead of
loading every set of weights.  Old checkpoints without a sidecar still work.
"""

from __future__ import annotations

import json
import os
import time

import torch

from . import paths
from .config import GPTConfig, param_count
from .console import say
from .hardware import hw_profile, infer_bytes
from .model import GPT
from .tokenizers import tok_from_state

STAGE_RANK = {"pretrain": 0, "sft": 1, "dpo": 2, "rl": 3}


def sidecar_path(path: str) -> str:
    stem, _ = os.path.splitext(path)
    return stem + ".json"


def _write_json_atomic(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def save_checkpoint(model: GPT, tok, path: str, meta: dict | None = None) -> str:
    """Atomically save weights, tokenizer and a fast metadata sidecar."""
    path = os.path.normpath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    meta = dict(meta or {})
    meta.setdefault("time", time.time())
    meta.setdefault("params", param_count(model.config, non_embedding=False))
    payload = {
        "model": model.state_dict(),
        "config": model.config.to_dict(),
        "tokenizer": tok.state(),
        "meta": meta,
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    _write_json_atomic(
        sidecar_path(path),
        {
            "config": model.config.to_dict(),
            "tokenizer_kind": tok.state().get("kind"),
            "meta": meta,
            "saved": time.time(),
        },
    )
    return path


def checkpoint_meta(path: str) -> dict | None:
    """Read only the small sidecar, if it is newer than the weights."""
    side = sidecar_path(path)
    if not os.path.exists(side):
        return None
    try:
        if os.path.getmtime(side) + 1e-6 < os.path.getmtime(path):
            return None
        with open(side, encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("config"), dict):
        return None
    return data


def load_checkpoint(path: str, device: str = "cpu", eval_mode: bool = True):
    """Load a checkpoint into a model on *device*."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = GPTConfig.from_dict(ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    if eval_mode:
        model.eval()
    tok = tok_from_state(ckpt["tokenizer"])
    return model, tok, ckpt.get("meta", {}), cfg


def scan_checkpoints(hw: dict | None = None, ckpt_dir: str | None = None) -> list[dict]:
    """Describe available checkpoints without loading every weight tensor."""
    hw = hw or hw_profile()
    directory = ckpt_dir or paths.CKPT_DIR
    filenames: list[str] = []
    if os.path.isdir(directory):
        filenames.extend(
            os.path.join(directory, name)
            for name in sorted(os.listdir(directory))
            if name.endswith(".pt") and not name.endswith(".tmp")
        )
    if paths.LEGACY_CKPT and os.path.isfile(paths.LEGACY_CKPT):
        filenames.append(paths.LEGACY_CKPT)

    metas: list[dict] = []
    for path in filenames:
        path = os.path.normpath(path)
        config_dict = None
        meta: dict = {}
        side = checkpoint_meta(path)
        if side is not None:
            config_dict = side.get("config")
            meta = side.get("meta", {}) or {}
        else:
            try:
                try:
                    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                except (TypeError, RuntimeError, OSError):
                    ckpt = torch.load(path, map_location="cpu", weights_only=True)
                config_dict = ckpt.get("config")
                meta = ckpt.get("meta", {}) or {}
            except Exception:
                continue
        try:
            cfg = GPTConfig.from_dict(config_dict or {})
        except (TypeError, ValueError):
            continue
        metas.append(
            {
                "path": path,
                "infer_bytes": infer_bytes(cfg, hw),
                "nats_per_char": meta.get("nats_per_char"),
                "time": meta.get("time", os.path.getmtime(path)),
                "config": cfg,
                "stage": meta.get("stage", "pretrain"),
                "root": meta.get("root"),
                "params": meta.get("params", param_count(cfg, non_embedding=False)),
                "meta": meta,
            }
        )
    return metas


def choose_checkpoint(metas: list[dict], mem_budget: float) -> dict | None:
    """Pick the best checkpoint that fits: newest post-training stage wins."""
    ok = [m for m in metas if m["infer_bytes"] <= mem_budget]
    if not ok:
        return None
    roots = [m for m in ok if not m.get("root")]
    if not roots:
        return max(ok, key=lambda m: m.get("time", 0.0))
    base = min(
        roots,
        key=lambda m: (
            m.get("nats_per_char") is None,
            m.get("nats_per_char") if m.get("nats_per_char") is not None else 0.0,
            -m.get("time", 0.0),
        ),
    )
    family = [m for m in ok if m.get("root") == base["path"]] + [base]
    return max(family, key=lambda m: (STAGE_RANK.get(m.get("stage", "pretrain"), 0), m.get("time", 0.0)))


def resolve_base(path: str | None, hw: dict) -> str:
    if path:
        path = os.path.normpath(path)
        if not os.path.isfile(path):
            raise SystemExit(f"checkpoint not found: {path}")
        return path
    pick = choose_checkpoint(scan_checkpoints(hw), hw["mem_bytes"] * 0.6)
    if pick is None:
        raise SystemExit(
            "no checkpoint fits this machine; train a smaller model first "
            "(mygpt train --preset auto)"
        )
    return pick["path"]


def save_stage(
    model: GPT,
    tok,
    parent_path: str,
    parent_meta: dict,
    stage: str,
    extra: dict | None = None,
    tag: str | None = None,
    ckpt_dir: str | None = None,
) -> str:
    root = parent_meta.get("root") or os.path.normpath(parent_path)
    meta = {
        "stage": stage,
        "root": root,
        "parent": os.path.normpath(parent_path),
        "nats_per_char": None,
        "params": param_count(model.config, non_embedding=False),
        "time": time.time(),
        **(extra or {}),
    }
    base_tag = os.path.splitext(os.path.basename(root))[0]
    directory = ckpt_dir or paths.CKPT_DIR
    path = os.path.join(directory, f"{base_tag}-{tag or stage}.pt")
    return save_checkpoint(model, tok, path, meta)


_MODEL_CACHE: dict = {}


def load_all():
    """Load the checkpoint chosen for this machine and cache it."""
    hw = hw_profile()
    metas = scan_checkpoints(hw)
    if not metas:
        raise SystemExit(f"no checkpoint in {paths.CKPT_DIR}/ — run train first")
    pick = choose_checkpoint(metas, hw["mem_bytes"] * 0.6)
    if pick is None:
        raise SystemExit(
            "no checkpoint fits available memory; train a smaller model "
            "(mygpt train --preset auto)"
        )
    key = (pick["path"], os.path.getmtime(pick["path"]))
    if key not in _MODEL_CACHE:
        model, tok, meta, _cfg = load_checkpoint(pick["path"], hw["device"])
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = (model, tok)
        npc = pick.get("nats_per_char")
        say(
            f"serving: {pick['path']} on {hw['name']}"
            + (f" (held-out {npc:.4f} nats/char)" if npc is not None else " (no validation record)")
        )
    return _MODEL_CACHE[key]


def clear_model_cache() -> None:
    _MODEL_CACHE.clear()


__all__ = [
    "STAGE_RANK",
    "save_checkpoint",
    "load_checkpoint",
    "scan_checkpoints",
    "choose_checkpoint",
    "resolve_base",
    "save_stage",
    "load_all",
    "clear_model_cache",
    "sidecar_path",
]
