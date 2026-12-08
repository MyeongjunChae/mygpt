"""Model configuration, presets and parameter accounting.

The numbers here are intentionally explicit: ``param_count`` is used by the
auto-fit logic, the UI and the tests, and it must agree with
``GPT.num_params()``.  Keep the two in sync when adding a layer type.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.1
    arch: str = "gpt2"
    n_kv_head: int = 0
    ffn_hidden: int = 0
    n_expert: int = 0
    n_expert_used: int = 2
    n_shared_expert: int = 0
    qk_norm: bool = True
    rope_theta: float = 10000.0
    attn: str = "gqa"
    kv_rank: int = 0
    rope_dim: int = 0
    n_mtp: int = 0
    mtp_weight: float = 0.3
    rope_scale: float = 1.0
    rope_orig_ctx: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.arch not in ("gpt2", "modern"):
            raise ValueError(f"arch must be 'gpt2' or 'modern', got {self.arch!r}")
        for name in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        d_head = self.n_embd // self.n_head
        if self.arch == "modern" and d_head % 2 != 0:
            raise ValueError(f"head dimension must be even for RoPE, got {d_head}")
        if self.n_kv_head < 0:
            raise ValueError("n_kv_head must be >= 0")
        if self.n_kv_head and self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be a multiple of n_kv_head")
        if self.attn not in ("gqa", "mla"):
            raise ValueError(f"attn must be 'gqa' or 'mla', got {self.attn!r}")
        if self.n_expert < 0 or self.n_shared_expert < 0:
            raise ValueError("expert counts must be >= 0")
        if self.n_expert:
            if not 1 <= self.n_expert_used <= self.n_expert:
                raise ValueError("1 <= n_expert_used <= n_expert is required")
        if self.n_mtp < 0:
            raise ValueError("n_mtp must be >= 0")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")
        if self.rope_scale < 1.0:
            raise ValueError("rope_scale must be >= 1")
        if self.rope_orig_ctx < 0 or self.ffn_hidden < 0 or self.kv_rank < 0 or self.rope_dim < 0:
            raise ValueError("ffn_hidden / kv_rank / rope_dim / rope_orig_ctx cannot be negative")
        if self.arch == "gpt2":
            if self.attn != "gqa" or self.n_expert or self.n_mtp:
                raise ValueError(
                    "gpt2 architecture does not support attn='mla', MoE or MTP; "
                    "use arch='modern'"
                )

    @classmethod
    def from_dict(cls, data: dict) -> "GPTConfig":
        """Build a config from a checkpoint, ignoring unknown future keys."""
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(data).items() if k in allowed})

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self, **changes) -> "GPTConfig":
        data = self.to_dict()
        data.update(changes)
        return GPTConfig(**data)


# The GPT-3 13B preset in the original file used n_embd=5140, which is not
# divisible by n_head=40.  5120 is the actual GPT-3 13B width.
PRESETS: dict[str, GPTConfig] = {
    "gpt2": GPTConfig(50257, 1024, 12, 12, 768),
    "gpt2-medium": GPTConfig(50257, 1024, 24, 16, 1024),
    "gpt2-large": GPTConfig(50257, 1024, 36, 20, 1280),
    "gpt2-xl": GPTConfig(50257, 1024, 48, 25, 1600),
    "gpt3-small": GPTConfig(50257, 2048, 12, 12, 768),
    "gpt3-medium": GPTConfig(50257, 2048, 24, 16, 1024),
    "gpt3-large": GPTConfig(50257, 2048, 24, 16, 1536),
    "gpt3-xl": GPTConfig(50257, 2048, 24, 16, 2048),
    "gpt3-2.7B": GPTConfig(50257, 2048, 32, 32, 2560),
    "gpt3-6.7B": GPTConfig(50257, 2048, 32, 32, 4096),
    "gpt3-13B": GPTConfig(50257, 2048, 40, 40, 5120),
    "gpt3-175B": GPTConfig(50257, 2048, 96, 96, 12288),
    "gpt4-est": GPTConfig(50257, 8192, 120, 96, 12288),
    "cpu-demo": GPTConfig(65, 256, 4, 8, 256),
    "modern-demo": GPTConfig(65, 256, 4, 8, 256, arch="modern", n_kv_head=4),
    "modern-10m": GPTConfig(99, 256, 6, 8, 384, arch="modern", n_kv_head=4),
    "modern-moe-demo": GPTConfig(
        65,
        256,
        4,
        8,
        256,
        arch="modern",
        n_kv_head=4,
        n_expert=4,
        n_expert_used=2,
        n_shared_expert=1,
        ffn_hidden=192,
    ),
    "llama3-8b": GPTConfig(
        128256,
        8192,
        32,
        32,
        4096,
        arch="modern",
        n_kv_head=8,
        ffn_hidden=14336,
        rope_theta=500000.0,
        qk_norm=False,
    ),
    "mixtral-8x7b": GPTConfig(
        32000,
        32768,
        32,
        32,
        4096,
        arch="modern",
        n_kv_head=8,
        ffn_hidden=14336,
        n_expert=8,
        n_expert_used=2,
        rope_theta=1000000.0,
        qk_norm=False,
    ),
}


def mla_dims(cfg: GPTConfig) -> tuple[int, int]:
    """Return (latent KV rank, decoupled RoPE key width) for MLA."""
    dh = cfg.n_embd // cfg.n_head
    return (cfg.kv_rank or max(8, cfg.n_embd // 4)), (cfg.rope_dim or max(2, (dh // 2) // 2 * 2))


def rope_width(cfg: GPTConfig) -> int:
    return mla_dims(cfg)[1] if cfg.attn == "mla" else cfg.n_embd // cfg.n_head


def ffn_dim(cfg: GPTConfig) -> int:
    return cfg.ffn_hidden or ((int(8 * cfg.n_embd / 3) + 7) // 8) * 8


def param_count(cfg: GPTConfig, non_embedding: bool = True) -> int:
    """Analytical parameter count, matching ``GPT.num_params``."""
    d = cfg.n_embd
    if cfg.arch == "modern":
        dh = d // cfg.n_head
        if cfg.attn == "mla":
            r, dr = mla_dims(cfg)
            h = cfg.n_head
            attn = d * h * (dh + dr) + d * r + r + 2 * r * h * dh + d * dr + h * dh * d
        else:
            kv = cfg.n_kv_head or cfg.n_head
            attn = 2 * d * d + 2 * d * kv * dh + (2 * dh if cfg.qk_norm else 0)
        expert = 3 * d * ffn_dim(cfg)
        if cfg.n_expert:
            mlp = expert * (cfg.n_expert + cfg.n_shared_expert) + d * cfg.n_expert
        else:
            mlp = expert
        layer = attn + mlp + 2 * d
        total = cfg.n_layer * layer + d + cfg.n_mtp * (layer + 2 * d * d + 2 * d)
        if not non_embedding:
            total += cfg.vocab_size * d
        return total

    # GPT-2: 4*d*d attention + 8*d*d MLP + two LayerNorms per block.
    # Each block is 12*d*d + 13*d: qkv/proj (4d*d + 4d), MLP (8d*d + 5d)
    # and ln1/ln2 (4d).  The final ln_f adds 2*d.
    per_layer = 12 * d * d + 13 * d
    total = cfg.n_layer * per_layer + 2 * d
    if not non_embedding:
        total += cfg.vocab_size * d + cfg.block_size * d
    return total


def active_param_count(cfg: GPTConfig) -> int:
    """Parameters touched by one token (MoE experts are sparse)."""
    if cfg.arch != "modern" or not cfg.n_expert:
        return param_count(cfg)
    expert = 3 * cfg.n_embd * ffn_dim(cfg)
    skipped = (cfg.n_expert - cfg.n_expert_used) * expert * cfg.n_layer
    return param_count(cfg) - skipped


AUTO_LADDER = [
    ("auto-xs", 2, 4, 2, 128, 0),
    ("auto-s", 4, 8, 4, 256, 0),
    ("auto-m", 6, 8, 4, 384, 0),
    ("auto-l", 8, 8, 4, 512, 0),
    ("auto-xl", 12, 12, 4, 768, 0),
    ("auto-2xl", 16, 16, 4, 1024, 0),
    ("auto-3xl", 24, 16, 4, 1536, 0),
    ("auto-4xl", 32, 32, 8, 2048, 0),
    ("auto-5xl", 32, 32, 8, 4096, 0),
    ("auto-moe-m", 6, 8, 4, 384, 8),
    ("auto-moe-xl", 12, 12, 4, 768, 8),
]


def ladder_config(row, vocab_size: int, block_size: int) -> GPTConfig:
    name, n_layer, n_head, n_kv, n_embd, n_expert = row
    del name
    return GPTConfig(
        vocab_size,
        block_size,
        n_layer,
        n_head,
        n_embd,
        dropout=0.0,
        arch="modern",
        n_kv_head=n_kv,
        n_expert=n_expert,
        n_expert_used=2 if n_expert else 0,
        n_shared_expert=1 if n_expert else 0,
        ffn_hidden=(((n_embd * 2) // 3 + 7) // 8) * 8 if n_expert else 0,
    )


def human_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def preset_meta(name: str, cfg: GPTConfig) -> dict:
    """JSON-friendly description used by the web UI."""
    return {
        **cfg.to_dict(),
        "name": name,
        "params": param_count(cfg),
        "active_params": active_param_count(cfg),
        "desc": PRESET_DESCRIPTIONS.get(name, ""),
    }


PRESET_DESCRIPTIONS = {
    "cpu-demo": "이 PC에서 몇 분 안에 도는 실험 규모",
    "modern-10m": "복합 구조 9.7M — CPU 학습 상한 근처",
    "modern-demo": "RoPE+GQA+SwiGLU 복합 구조 실험 규모",
    "modern-moe-demo": "복합 구조 + MoE 실험 규모",
    "llama3-8b": "Llama 3 8B 구조 재현 (GPU 필요)",
    "mixtral-8x7b": "Mixtral 8x7B 구조 재현 (MoE, GPU 필요)",
    "gpt2": "GPT-2 124M",
    "gpt2-medium": "GPT-2 355M",
    "gpt2-large": "GPT-2 774M",
    "gpt2-xl": "GPT-2 1.5B",
    "gpt3-small": "GPT-3 125M",
    "gpt3-medium": "GPT-3 350M",
    "gpt3-large": "GPT-3 760M",
    "gpt3-xl": "GPT-3 1.3B",
    "gpt3-2.7B": "GPT-3 2.7B",
    "gpt3-6.7B": "GPT-3 6.7B",
    "gpt3-13B": "GPT-3 13B",
    "gpt3-175B": "GPT-3 175B — GPU 수백 장 필요",
    "gpt4-est": "GPT-4 추정 — dense 등가 ~218B",
    "auto": "이 기계의 메모리에 맞는 가장 큰 모델 자동 선택",
}
