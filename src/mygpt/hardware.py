"""Hardware probing, memory estimation and automatic model sizing.

The estimates are deliberately conservative heuristics, not promises.
They exist to stop a user from launching a training run that will obviously
swap or OOM, and to pick a sensible default on machines with no GPU.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable

import torch

from .config import AUTO_LADDER, GPTConfig, active_param_count, ladder_config, mla_dims, param_count


def system_free_ram() -> int:
    """Best-effort available system memory in bytes."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.ullAvailPhys)

        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="ascii", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("MemAvailable"):
                        return int(line.split()[1]) * 1024

        if sys.platform == "darwin":
            import subprocess

            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
            # macOS has no cheap "available" figure; half of RAM is a safe guess.
            return total // 2
    except Exception:
        pass
    return 4 * 1024**3


def resolve_device(device: str | None = None) -> str:
    """Normalise a user supplied device string to 'cuda' or 'cpu'."""
    requested = (device or "auto").strip().lower()
    if requested in ("", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda:"):
        return requested if torch.cuda.is_available() else "cpu"
    if requested == "mps":
        return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    raise ValueError(f"unknown device: {device!r}")


def hw_profile(device: str | None = None) -> dict:
    """Return a JSON-friendly profile of the compute device."""
    dev = resolve_device(device)
    if dev.startswith("cuda") and torch.cuda.is_available():
        index = int(dev.split(":")[1]) if ":" in dev else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        return {
            "device": dev,
            "name": torch.cuda.get_device_name(index),
            "mem_bytes": int(free),
            "total_bytes": int(total),
            "weight_bytes": 4,
            "act_bytes": 2,
            "cpu_count": os.cpu_count() or 1,
        }
    return {
        "device": "cpu",
        "name": f"CPU x{os.cpu_count() or 1}",
        "mem_bytes": system_free_ram(),
        "total_bytes": system_free_ram(),
        "weight_bytes": 4,
        "act_bytes": 4,
        "cpu_count": os.cpu_count() or 1,
    }


def configure_torch(device: str) -> None:
    """Enable the fast-but-safe math paths for the chosen device."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.backends.cudnn.allow_tf32 = True
        except AttributeError:
            pass
        try:
            torch.set_float32_matmul_precision("high")
        except (RuntimeError, AttributeError):
            pass


def kv_bytes_per_token(cfg: GPTConfig) -> int:
    """Number of elements in the KV cache for one token, one layer."""
    dh = cfg.n_embd // cfg.n_head
    if cfg.arch == "modern" and cfg.attn == "mla":
        return sum(mla_dims(cfg))
    if cfg.arch == "modern":
        return 2 * (cfg.n_kv_head or cfg.n_head) * dh
    return 2 * cfg.n_head * dh


def infer_bytes(cfg: GPTConfig, hw: dict) -> int:
    """Estimate peak inference memory (weights + KV cache + overhead)."""
    weights = param_count(cfg, non_embedding=False) * hw.get("weight_bytes", 4)
    kv = cfg.n_layer * kv_bytes_per_token(cfg) * cfg.block_size * hw.get("act_bytes", 4)
    return int((weights + kv) * 1.2)


def train_bytes(cfg: GPTConfig, hw: dict, batch: int) -> int:
    """Estimate peak training memory (params + grads + AdamW + activations)."""
    params = param_count(cfg, non_embedding=False)
    block, d, heads = cfg.block_size, cfg.n_embd, cfg.n_head
    act_bytes = hw.get("act_bytes", 4)
    # 34*d covers the linear layers, 5*heads*block covers attention scores.
    activations = cfg.n_layer * max(batch, 1) * block * (34 * d + 5 * heads * block) * act_bytes // 2
    # fp32 weights + fp32 gradients + two AdamW moments + master copy.
    return int(params * 16 + activations + params * 4)


def auto_fit(
    hw: dict,
    vocab_size: int,
    block_size: int,
    batch: int,
    n_tokens: int | None = None,
    mode: str = "train",
    budget: float = 0.6,
    data_cap: bool = True,
):
    """Pick the largest ladder model that fits the memory budget.

    ``data_cap`` keeps the parameter count within roughly 5 tokens per
    parameter, which prevents the auto preset from choosing a 100M model for
    a 2MB corpus where it would memorise instead of generalise.
    """
    if mode not in ("train", "infer"):
        raise ValueError("mode must be 'train' or 'infer'")
    budget = min(max(float(budget), 0.1), 0.95)
    limit = hw["mem_bytes"] * budget
    rows = sorted(AUTO_LADDER, key=lambda row: param_count(ladder_config(row, vocab_size, block_size)))
    best: tuple[str, GPTConfig] | None = None
    fits = False
    for row in rows:
        cfg = ladder_config(row, vocab_size, block_size)
        need = train_bytes(cfg, hw, batch) if mode == "train" else infer_bytes(cfg, hw)
        if need > limit:
            continue
        if data_cap and n_tokens is not None and param_count(cfg) > max(1_000_000, n_tokens // 5):
            continue
        best = (row[0], cfg)
        fits = True
    if best is None:
        return rows[0][0], ladder_config(rows[0], vocab_size, block_size), False
    return best[0], best[1], fits


def fit_table(vocab_size: int, block_size: int, batch: int, hw: dict) -> Iterable[dict]:
    """Rows for the ``mygpt fit`` command."""
    limit = hw["mem_bytes"] * 0.6
    for row in sorted(AUTO_LADDER, key=lambda r: param_count(ladder_config(r, vocab_size, block_size))):
        cfg = ladder_config(row, vocab_size, block_size)
        tb = train_bytes(cfg, hw, batch)
        ib = infer_bytes(cfg, hw)
        yield {
            "name": row[0],
            "params": param_count(cfg),
            "active": active_param_count(cfg),
            "train_bytes": tb,
            "infer_bytes": ib,
            "train_ok": tb <= limit,
            "infer_ok": ib <= limit,
        }
