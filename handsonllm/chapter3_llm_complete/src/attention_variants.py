"""Small tensor utilities for attention variants and rotary embeddings."""
from __future__ import annotations
import math
import torch


def causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """True where query position i is allowed to attend to key position j."""
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device))


def sliding_window_mask(seq_len: int, window_size: int, device=None) -> torch.Tensor:
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    q = torch.arange(seq_len, device=device)[:, None]
    k = torch.arange(seq_len, device=device)[None, :]
    return (k <= q) & (k >= q - window_size + 1)


def attention_layout(num_query_heads: int, num_kv_heads: int) -> dict:
    if num_query_heads % num_kv_heads != 0:
        raise ValueError("num_query_heads must be divisible by num_kv_heads")
    if num_kv_heads == num_query_heads:
        kind = "multi-head attention (MHA)"
    elif num_kv_heads == 1:
        kind = "multi-query attention (MQA)"
    else:
        kind = "grouped-query attention (GQA)"
    return {
        "kind": kind,
        "query_heads": num_query_heads,
        "kv_heads": num_kv_heads,
        "queries_per_kv_head": num_query_heads // num_kv_heads,
    }


def apply_rope(x: torch.Tensor, positions: torch.Tensor | None = None,
               base: float = 10000.0) -> torch.Tensor:
    """Apply rotary positional embeddings to [..., seq, head_dim] tensors.

    The last dimension must be even. This teaching version rotates pairs of
    dimensions; it is suitable for illustrating the operation, not a drop-in
    replacement for every production RoPE implementation/scaling variant.
    """
    if x.shape[-1] % 2:
        raise ValueError("head_dim must be even for this simple RoPE implementation")
    seq_len, dim = x.shape[-2], x.shape[-1]
    device, dtype = x.device, x.dtype
    if positions is None:
        positions = torch.arange(seq_len, device=device)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    angles = torch.outer(positions.float(), inv_freq)
    cos = angles.cos().to(dtype).view(*([1] * (x.ndim - 2)), seq_len, dim // 2)
    sin = angles.sin().to(dtype).view(*([1] * (x.ndim - 2)), seq_len, dim // 2)
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 mask: torch.Tensor | None = None):
    d = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights
