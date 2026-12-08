"""The transformer: GPT-2 blocks and a modern Llama/DeepSeek-style stack.

Highlights
----------
* GPT-2 path now uses PyTorch's fused scaled-dot-product attention and a KV
  cache, so generation is O(T) instead of O(T^2) per token.
* Modern path supports GQA, MLA (latent KV cache), QK-RMSNorm, SwiGLU, MoE,
  MTP and YaRN-style context extension.
* ``GPTConfig`` validates impossible combinations early (for example a
  head count that does not divide the embedding width).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig, ffn_dim, mla_dims, rope_width


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def rope_inv_freq(
    d_head: int,
    theta: float,
    device,
    scale: float = 1.0,
    orig_ctx: int = 0,
):
    """Inverse frequencies, with the YaRN low-frequency interpolation rule."""
    inv = 1.0 / (theta ** (torch.arange(0, d_head, 2, device=device).float() / d_head))
    if scale <= 1.0:
        return inv, 1.0
    wavelength = 2 * math.pi / inv
    ratio = orig_ctx / wavelength if orig_ctx else torch.zeros_like(inv)
    gamma = ((ratio - 1.0) / (32.0 - 1.0)).clamp(0.0, 1.0)
    return inv / scale * (1.0 - gamma) + inv * gamma, 0.1 * math.log(scale) + 1.0


def rope_cos_sin(
    T: int,
    d_head: int,
    theta: float,
    device,
    start: int = 0,
    scale: float = 1.0,
    orig_ctx: int = 0,
):
    inv, mscale = rope_inv_freq(d_head, theta, device, scale, orig_ctx)
    freqs = torch.outer(torch.arange(start, start + T, device=device).float(), inv)
    return freqs.cos() * mscale, freqs.sin() * mscale


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    h = x.size(-1) // 2
    x1, x2 = x[..., :h], x[..., h:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _sdpa(q, k, v, past: int, dropout: float, gqa: bool = False):
    """Causal SDPA that also works for a one-token decoding step.

    ``past`` is the number of cached keys *before* the current query block.
    When it is zero the fused causal kernel is used; when it is nonzero and a
    single token is decoded no mask is needed (it may attend to every key).
    """
    if past == 0:
        kwargs = {"is_causal": True}
    elif q.size(2) == 1:
        kwargs = {"is_causal": False}
    else:
        S = k.size(2)
        mask = torch.ones(q.size(2), S, dtype=torch.bool, device=q.device).tril(diagonal=past)
        kwargs = {"attn_mask": mask}
    kwargs["dropout_p"] = dropout
    if gqa and k.size(1) != q.size(1):
        try:
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)
        except TypeError:
            # Older PyTorch: expand K/V explicitly.
            rep = q.size(1) // k.size(1)
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


class CausalSelfAttention(nn.Module):
    """Classic GPT-2 multi-head self-attention."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.d_head = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_head).transpose(1, 2)

        past = 0
        if cache is not None:
            past = cache[0].size(2)
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)

        dropout = self.attn_dropout.p if self.training else 0.0
        y = _sdpa(q, k, v, past, dropout)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y)), new_cache


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor, cache=None):
        h, new_cache = self.attn(self.ln1(x), cache)
        x = x + h
        return x + self.mlp(self.ln2(x)), new_cache


class ModernAttention(nn.Module):
    """RoPE + optional QK-RMSNorm + grouped-query attention."""

    def __init__(self, c: GPTConfig):
        super().__init__()
        if c.n_embd % c.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.H = c.n_head
        self.KV = c.n_kv_head or c.n_head
        if self.H % self.KV != 0:
            raise ValueError("n_head must be a multiple of n_kv_head")
        self.dh = c.n_embd // c.n_head
        if self.dh % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")
        self.q = nn.Linear(c.n_embd, self.H * self.dh, bias=False)
        self.k = nn.Linear(c.n_embd, self.KV * self.dh, bias=False)
        self.v = nn.Linear(c.n_embd, self.KV * self.dh, bias=False)
        self.proj = nn.Linear(self.H * self.dh, c.n_embd, bias=False)
        self.q_norm = RMSNorm(self.dh) if c.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.dh) if c.qk_norm else nn.Identity()
        self.dropout = c.dropout

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.H, self.dh).transpose(1, 2)
        k = self.k(x).view(B, T, self.KV, self.dh).transpose(1, 2)
        v = self.v(x).view(B, T, self.KV, self.dh).transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)

        past = 0
        if cache is not None:
            past = cache[0].size(2)
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        dropout = self.dropout if self.training else 0.0
        y = _sdpa(q, k, v, past, dropout, gqa=self.KV != self.H)
        return self.proj(y.transpose(1, 2).reshape(B, T, -1)), new_cache


class MLAAttention(nn.Module):
    """DeepSeek-style multi-head latent attention.

    The cache stores the compressed latent ``c`` and the decoupled RoPE key
    ``kr`` only, which is what makes the serving cache much smaller than GQA.
    """

    def __init__(self, c: GPTConfig):
        super().__init__()
        if c.n_embd % c.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.H = c.n_head
        self.dn = c.n_embd // c.n_head
        self.r, self.dr = mla_dims(c)
        if self.dr % 2 != 0:
            raise ValueError("MLA RoPE dimension must be even")
        d = c.n_embd
        self.q = nn.Linear(d, self.H * (self.dn + self.dr), bias=False)
        self.dkv = nn.Linear(d, self.r, bias=False)
        self.kv_norm = RMSNorm(self.r)
        self.uk = nn.Linear(self.r, self.H * self.dn, bias=False)
        self.uv = nn.Linear(self.r, self.H * self.dn, bias=False)
        self.kr = nn.Linear(d, self.dr, bias=False)
        self.proj = nn.Linear(self.H * self.dn, d, bias=False)
        self.dropout = c.dropout

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.H, self.dn + self.dr).transpose(1, 2)
        q = torch.cat([q[..., : self.dn], apply_rope(q[..., self.dn :], cos, sin)], dim=-1)

        c = self.kv_norm(self.dkv(x))
        kr = apply_rope(self.kr(x).unsqueeze(1), cos, sin)
        past = 0
        if cache is not None:
            past = cache[0].size(1)
            c = torch.cat([cache[0], c], dim=1)
            kr = torch.cat([cache[1], kr], dim=2)
        new_cache = (c, kr)

        S = c.size(1)
        k_nope = self.uk(c).view(B, S, self.H, self.dn).transpose(1, 2)
        v = self.uv(c).view(B, S, self.H, self.dn).transpose(1, 2)
        k = torch.cat([k_nope, kr.expand(-1, self.H, -1, -1)], dim=-1)
        dropout = self.dropout if self.training else 0.0
        y = _sdpa(q, k, v, past, dropout)
        return self.proj(y.transpose(1, 2).reshape(B, T, -1)), new_cache


class SwiGLU(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        h = ffn_dim(c)
        self.w1 = nn.Linear(c.n_embd, h, bias=False)
        self.w3 = nn.Linear(c.n_embd, h, bias=False)
        self.w2 = nn.Linear(h, c.n_embd, bias=False)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class MoE(nn.Module):
    """Top-k routed experts plus optional always-on shared experts."""

    def __init__(self, c: GPTConfig):
        super().__init__()
        self.E = c.n_expert
        self.k = min(c.n_expert_used, c.n_expert)
        if self.E <= 0 or self.k <= 0:
            raise ValueError("MoE needs n_expert and n_expert_used >= 1")
        self.router = nn.Linear(c.n_embd, self.E, bias=False)
        self.experts = nn.ModuleList([SwiGLU(c) for _ in range(self.E)])
        self.shared = nn.ModuleList([SwiGLU(c) for _ in range(c.n_shared_expert)])
        self.register_buffer("aux_loss", torch.zeros(()), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        flat = x.reshape(-1, C)
        logits = self.router(flat).float()
        w, idx = logits.topk(self.k, dim=-1)
        w = F.softmax(w, dim=-1)

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            hit = idx == e
            rows = hit.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            gate = (w * hit)[rows].sum(-1, keepdim=True).to(flat.dtype)
            out.index_add_(0, rows, (expert(flat[rows]) * gate).to(out.dtype))
        for shared in self.shared:
            out = out + shared(flat)

        frac = F.one_hot(idx, self.E).sum(1).float().mean(0) / self.k
        self.aux_loss = self.E * (F.softmax(logits, -1).mean(0) * frac).sum()
        return out.view(B, T, C)


class ModernBlock(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(c.n_embd), RMSNorm(c.n_embd)
        self.attn = MLAAttention(c) if c.attn == "mla" else ModernAttention(c)
        self.mlp = MoE(c) if c.n_expert else SwiGLU(c)

    def forward(self, x, cos, sin, cache=None):
        h, new_cache = self.attn(self.norm1(x), cos, sin, cache)
        x = x + h
        return x + self.mlp(self.norm2(x)), new_cache


class MTPModule(nn.Module):
    """Multi-token prediction head (one extra block per prediction depth)."""

    def __init__(self, c: GPTConfig):
        super().__init__()
        self.norm_h, self.norm_e = RMSNorm(c.n_embd), RMSNorm(c.n_embd)
        self.merge = nn.Linear(2 * c.n_embd, c.n_embd, bias=False)
        self.block = ModernBlock(c)

    def forward(self, h, e, cos, sin):
        z = self.merge(torch.cat([self.norm_h(h), self.norm_e(e)], dim=-1))
        return self.block(z, cos, sin)[0]


def masked_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    n = (targets != -100).sum().clamp(min=1)
    return (
        F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        / n
    )


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.modern = config.arch == "modern"
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        if self.modern:
            self.blocks = nn.ModuleList([ModernBlock(config) for _ in range(config.n_layer)])
            self.ln_f = RMSNorm(config.n_embd)
        else:
            self.wpe = nn.Embedding(config.block_size, config.n_embd)
            self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
            self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.mtp = nn.ModuleList([MTPModule(config) for _ in range(config.n_mtp)] if self.modern else [])
        if self.modern:
            self._init_modern()
        else:
            self._init_gpt2()

    def _init_modern(self) -> None:
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, std)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(param, 0.0, std / (2 * self.config.n_layer) ** 0.5)
        nn.init.normal_(self.wte.weight, 0.0, std)

    def _init_gpt2(self) -> None:
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0.0, std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, 0.0, std)
        for name, param in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(param, 0.0, std / (2 * self.config.n_layer) ** 0.5)

    def _trunk(self, idx: torch.Tensor, kv: list | None = None):
        T = idx.size(1)
        cos = sin = None
        cfg = self.config
        past = 0 if (kv is None or kv[0] is None) else kv[0][0].size(-2)
        if past + T > cfg.block_size:
            raise ValueError(f"sequence length {past + T} exceeds block_size {cfg.block_size}")

        if self.modern:
            cos, sin = rope_cos_sin(
                T,
                rope_width(cfg),
                cfg.rope_theta,
                idx.device,
                start=past,
                scale=cfg.rope_scale,
                orig_ctx=cfg.rope_orig_ctx,
            )
            x = self.wte(idx)
            for i, block in enumerate(self.blocks):
                x, new = block(x, cos, sin, None if kv is None else kv[i])
                if kv is not None:
                    kv[i] = new
        else:
            pos = torch.arange(past, past + T, device=idx.device)
            x = self.wte(idx) + self.wpe(pos)
            for i, block in enumerate(self.blocks):
                x, new = block(x, None if kv is None else kv[i])
                if kv is not None:
                    kv[i] = new
        return self.ln_f(x), x, (cos, sin)

    def features(self, idx: torch.Tensor) -> torch.Tensor:
        return self._trunk(idx)[0]

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv: list | None = None,
    ):
        T = idx.size(1)
        xn, h, (cos, sin) = self._trunk(idx, kv)
        logits = self.lm_head(xn)
        loss = None
        if targets is not None:
            loss = masked_ce(logits, targets)
            if self.modern and self.training and self.config.n_expert:
                loss = loss + 0.01 * sum(b.mlp.aux_loss for b in self.blocks) / len(self.blocks)
            if self.modern and self.training and len(self.mtp) and kv is None:
                extra, h_prev = [], h
                for k, module in enumerate(self.mtp, start=1):
                    if T - k < 1:
                        break
                    h_prev = module(
                        h_prev[:, : T - k],
                        self.wte(idx[:, k:]),
                        cos[: T - k],
                        sin[: T - k],
                    )
                    extra.append(masked_ce(self.lm_head(self.ln_f(h_prev)), targets[:, k:]))
                if extra:
                    loss = loss + self.config.mtp_weight * sum(extra) / len(extra)
        return logits, loss

    def num_params(self, non_embedding: bool = True) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if not (non_embedding and n in ("wte.weight", "wpe.weight"))
        )

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.inference_mode()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """Sample continuations with a KV cache.

        ``temperature <= 0`` means greedy decoding.  ``top_p`` is applied
        after ``top_k`` and can be left as ``None`` to disable it.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if idx.numel() == 0:
            raise ValueError("prompt must contain at least one token")
        block = self.config.block_size
        n_layer = self.config.n_layer
        kv = [None] * n_layer
        generated: list[int] = []

        for _ in range(max_new_tokens):
            cached = 0 if kv[0] is None else kv[0][0].size(-2)
            if cached == 0 or cached >= block:
                kv = [None] * n_layer
                logits, _ = self(idx[:, -block:], kv=kv)
            else:
                logits, _ = self(idx[:, -1:], kv=kv)

            last = logits[:, -1, :].float()
            if repetition_penalty and repetition_penalty != 1.0 and generated:
                seen = torch.tensor(sorted(set(generated)), device=last.device, dtype=torch.long)
                values = last.index_select(-1, seen)
                last = last.clone()
                last[:, seen] = torch.where(values < 0, values * repetition_penalty, values / repetition_penalty)

            if temperature <= 0:
                nxt = last.argmax(dim=-1, keepdim=True)
            else:
                last = last / temperature
                if top_k is not None and top_k > 0:
                    kth = last.topk(min(top_k, last.size(-1)), dim=-1).values[:, -1:]
                    last = last.masked_fill(last < kth, float("-1e9"))
                probs = F.softmax(last, dim=-1)
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
                    cumulative = sorted_probs.cumsum(dim=-1)
                    keep = cumulative - sorted_probs < top_p
                    keep[..., 0] = True
                    filtered = torch.zeros_like(probs).scatter_(-1, sorted_idx, keep.to(probs.dtype))
                    probs = probs * filtered
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                nxt = torch.multinomial(probs, 1)

            idx = torch.cat([idx, nxt], dim=1)
            generated.append(int(nxt[0, 0].item()))
        return idx


__all__ = [
    "GPT",
    "RMSNorm",
    "CausalSelfAttention",
    "TransformerBlock",
    "ModernAttention",
    "MLAAttention",
    "SwiGLU",
    "MoE",
    "ModernBlock",
    "MTPModule",
    "masked_ce",
    "rope_cos_sin",
    "rope_inv_freq",
    "apply_rope",
]
