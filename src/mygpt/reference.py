"""NumPy reference implementations used by the guide and the test suite.

These are deliberately simple: they show the math that the PyTorch model
implements, and the tests use them to verify masking/causality independently
of the optimized kernels.
"""

from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = x.max(axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(n: int) -> np.ndarray:
    mask = np.zeros((n, n), dtype=np.float32)
    mask[np.triu_indices(n, k=1)] = -1e9
    return mask


def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray):
    T, d_k = Q.shape[-2], Q.shape[-1]
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d_k)
    scores = scores + causal_mask(T)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    B, T, d_model = x.shape
    return x.reshape(B, T, n_heads, d_model // n_heads).transpose(0, 2, 1, 3)


def merge_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    B, _, T, d_head = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, n_heads * d_head)


def multi_head_attention(x, Wq, Wk, Wv, Wo, n_heads: int) -> np.ndarray:
    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    Qh, Kh, Vh = split_heads(Q, n_heads), split_heads(K, n_heads), split_heads(V, n_heads)
    out_h, _ = scaled_dot_product_attention(Qh, Kh, Vh)
    return merge_heads(out_h, n_heads) @ Wo


__all__ = [
    "softmax",
    "causal_mask",
    "scaled_dot_product_attention",
    "split_heads",
    "merge_heads",
    "multi_head_attention",
]
