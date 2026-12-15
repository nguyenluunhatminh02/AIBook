#!/usr/bin/env python3
"""Visualize scaled dot-product causal self-attention and its Q/K/V stages."""
from pathlib import Path
import sys
import torch
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.attention_variants import causal_mask, scaled_dot_product_attention


def main():
    torch.manual_seed(42)
    tokens = ["The", "cat", "sat", "on", "mat"]
    seq_len, d_model, n_heads = len(tokens), 16, 4
    x = torch.randn(1, seq_len, d_model)
    head_dim = d_model // n_heads
    Wq = torch.randn(d_model, d_model) / d_model**0.5
    Wk = torch.randn(d_model, d_model) / d_model**0.5
    Wv = torch.randn(d_model, d_model) / d_model**0.5
    q = (x @ Wq).view(1, seq_len, n_heads, head_dim).transpose(1, 2)
    k = (x @ Wk).view(1, seq_len, n_heads, head_dim).transpose(1, 2)
    v = (x @ Wv).view(1, seq_len, n_heads, head_dim).transpose(1, 2)
    mask = causal_mask(seq_len).view(1, 1, seq_len, seq_len)
    attended, weights = scaled_dot_product_attention(q, k, v, mask)
    print("Q, K, V shape:", tuple(q.shape), tuple(k.shape), tuple(v.shape))
    print("Attention output shape:", tuple(attended.shape))
    print("Attention weights sum per query (head 0):", weights[0, 0].sum(-1).tolist())
    print("Causal mask prevents attending to future tokens:")
    print(mask[0, 0].int())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(mask[0, 0].int(), cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title("Causal attention mask")
    axes[1].imshow(weights[0, 0].detach().numpy(), cmap="viridis", vmin=0, vmax=1)
    axes[1].set_title("Attention weights (head 0)")
    for ax in axes:
        ax.set_xticks(range(seq_len), tokens, rotation=35)
        ax.set_yticks(range(seq_len), tokens)
        ax.set_xlabel("Key / previous token")
        ax.set_ylabel("Query / current token")
    fig.tight_layout()
    out = ROOT / "outputs" / "04_attention_mechanics.png"
    fig.savefig(out, dpi=150)
    print("Saved:", out.relative_to(ROOT))

if __name__ == "__main__":
    main()
