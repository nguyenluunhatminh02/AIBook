"""Chapter 9, Lesson 1: Unsupervised Learning & Clustering Fundamentals.

The experiment deliberately hides the generated class labels from K-Means.
The labels are used only afterward to evaluate whether the discovered groups
roughly match the synthetic data's known structure.

Run:
    python lesson_9_1_unsupervised_fundamentals.py

Dependencies:
    pip install numpy matplotlib scikit-learn
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score


RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    # 1) Generate a synthetic dataset.
    # y_true exists because make_blobs generates known groups, but we will NOT
    # give y_true to K-Means during training.
    X, y_true = make_blobs(
        n_samples=500,
        centers=3,
        cluster_std=[0.8, 1.0, 0.7],
        random_state=RANDOM_STATE,
    )

    print("=== Dataset ===")
    print(f"X shape: {X.shape}")
    print(f"y_true shape (kept hidden during training): {y_true.shape}")
    print("Training inputs: X only; no class labels are passed to K-Means.\n")

    # 2) Unsupervised training: K-Means receives only X.
    model = KMeans(
        n_clusters=3,
        n_init=10,
        random_state=RANDOM_STATE,
    )
    cluster_ids = model.fit_predict(X)

    print("=== Clustering result ===")
    print(f"Discovered cluster IDs: {np.unique(cluster_ids)}")
    print(f"Cluster sizes: {dict(sorted(Counter(cluster_ids).items()))}")
    print(f"Centroids (learned from X):\n{np.round(model.cluster_centers_, 2)}")

    # 3) Evaluate after training only. Cluster IDs are arbitrary, so use ARI,
    # which compares partitions without requiring cluster IDs to match labels.
    ari = adjusted_rand_score(y_true, cluster_ids)
    print(f"Adjusted Rand Index (post-training evaluation only): {ari:.4f}\n")

    # 4) Visualize known structure vs discovered clusters.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap="viridis", s=24, alpha=0.8)
    axes[0].set_title("Synthetic groups (hidden ground truth)")
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")

    axes[1].scatter(X[:, 0], X[:, 1], c=cluster_ids, cmap="viridis", s=24, alpha=0.8)
    axes[1].scatter(
        model.cluster_centers_[:, 0],
        model.cluster_centers_[:, 1],
        marker="X",
        s=220,
        c="red",
        edgecolors="black",
        linewidths=1.0,
        label="Learned centroids",
    )
    axes[1].set_title("K-Means discovered clusters (trained without labels)")
    axes[1].set_xlabel("Feature 1")
    axes[1].set_ylabel("Feature 2")
    axes[1].legend(loc="best")

    for ax in axes:
        ax.grid(alpha=0.2)

    plot_path = OUTPUT_DIR / "lesson_9_1_clustering_fundamentals.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"Saved plot: {plot_path}")


if __name__ == "__main__":
    main()
