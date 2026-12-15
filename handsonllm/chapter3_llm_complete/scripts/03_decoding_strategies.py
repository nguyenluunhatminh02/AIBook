#!/usr/bin/env python3
"""Compare greedy decoding, temperature, top-k, and nucleus (top-p) sampling."""
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.decoding import greedy, sample_next_token


def main():
    token_names = ["Paris", "London", "Rome", "Berlin", "Tokyo", "Madrid", "Other"]
    logits = torch.tensor([3.3, 2.6, 1.9, 1.4, 0.8, 0.4, -0.2], dtype=torch.float32)
    print("Greedy token:", token_names[int(greedy(logits))])
    settings = [
        (0.25, None, None, "Low temperature"),
        (1.0, None, None, "Temperature = 1"),
        (1.8, None, None, "High temperature"),
        (1.0, 3, None, "Top-k = 3"),
        (1.0, None, 0.80, "Top-p = 0.80"),
    ]
    torch.manual_seed(7)
    for temperature, top_k, top_p, name in settings:
        counts = np.zeros(len(token_names), dtype=int)
        for _ in range(1000):
            idx = sample_next_token(logits, temperature, top_k, top_p)
            counts[int(idx)] += 1
        print(f"{name:18s}: " + ", ".join(f"{token_names[i]}={counts[i]}" for i in range(len(token_names)) if counts[i]))

    probs = []
    labels = []
    for temperature, top_k, top_p, name in settings:
        scaled = logits / temperature
        if top_k is not None:
            kth = torch.topk(scaled, top_k).values[-1]
            scaled = scaled.masked_fill(scaled < kth, float("-inf"))
        if top_p is not None:
            from src.decoding import top_p_filter
            scaled = top_p_filter(scaled, top_p)
        probs.append(torch.softmax(scaled, dim=-1).numpy())
        labels.append(name)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(token_names))
    width = 0.15
    for i, (p, label) in enumerate(zip(probs, labels)):
        ax.bar(x + (i - 2) * width, p, width=width, label=label)
    ax.set_xticks(x, token_names, rotation=25)
    ax.set_ylabel("Probability")
    ax.set_title("How decoding settings reshape the next-token distribution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "outputs" / "03_decoding_distributions.png"
    fig.savefig(out, dpi=150)
    print("Saved:", out.relative_to(ROOT))

if __name__ == "__main__":
    main()
