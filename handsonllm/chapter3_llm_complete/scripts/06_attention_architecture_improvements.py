#!/usr/bin/env python3
"""Demonstrate local attention, MHA/MQA/GQA layouts, RoPE, and PyTorch SDPA."""
from pathlib import Path
import sys
import torch
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.attention_variants import (causal_mask, sliding_window_mask,
                                    attention_layout, apply_rope)


def main():
    seq_len = 16
    full = causal_mask(seq_len)
    local = sliding_window_mask(seq_len, window_size=4)
    print("Attention layouts (same 8 query heads):")
    for kv_heads in [8, 4, 1]:
        print(attention_layout(8, kv_heads))
    print("\nRoPE preserves vector norm (up to floating-point rounding):")
    torch.manual_seed(2)
    x = torch.randn(1, seq_len, 8)
    rotated = apply_rope(x)
    print("Max norm difference:", (x.norm(dim=-1) - rotated.norm(dim=-1)).abs().max().item())
    print("\nPyTorch SDPA available:", hasattr(torch.nn.functional, "scaled_dot_product_attention"))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(full.int(), cmap="Greys", vmin=0, vmax=1)
    axes[0].set_title("Full causal attention")
    axes[1].imshow(local.int(), cmap="Greys", vmin=0, vmax=1)
    axes[1].set_title("Local / sliding-window attention (w=4)")
    for ax in axes:
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
    fig.tight_layout()
    out = ROOT / "outputs" / "06_attention_variants.png"
    fig.savefig(out, dpi=150)
    print("Saved:", out.relative_to(ROOT))

if __name__ == "__main__":
    main()
