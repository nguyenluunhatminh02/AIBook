"""Train a tiny linear reward model on synthetic chosen/rejected pairs."""
from __future__ import annotations
import numpy as np
from common import DATA_DIR, OUTPUT_DIR, read_jsonl, write_json

rows = read_jsonl(DATA_DIR / "preference_pairs.jsonl")
# Features are synthetic human-rating dimensions, not embeddings from a real model.
X = np.array([r["chosen_features"] for r in rows], dtype=np.float64) - np.array([r["rejected_features"] for r in rows], dtype=np.float64)
# Pairwise reward objective: -log sigmoid(r_chosen - r_rejected)
w = np.zeros(X.shape[1], dtype=np.float64)
lr = 0.15
history = []
for step in range(400):
    margins = X @ w
    # derivative of softplus(-margin): -sigmoid(-margin)
    grad = -(X.T @ (1.0 / (1.0 + np.exp(np.clip(margins, -40, 40))))) / len(X)
    w -= lr * grad
    loss = float(np.mean(np.logaddexp(0.0, -(X @ w))))
    acc = float(np.mean((X @ w) > 0))
    if step % 20 == 0 or step == 399:
        history.append({"step": step, "pairwise_loss": loss, "preference_accuracy": acc})
        print(f"step={step:3d} loss={loss:.4f} preference_accuracy={acc:.3f}")
write_json(OUTPUT_DIR / "reward_model_toy_training.json", {"weights": w.tolist(), "history": history, "note": "Synthetic feature-based reward model; not an LLM reward model."})
