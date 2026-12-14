#!/usr/bin/env python3
"""Chapter 9, Lesson 9: DBSCAN on the two-moons dataset.

Run:
    python lesson_9_9_dbscan.py

This lab follows the DBSCAN example in Hands-On Machine Learning, 3rd ed.
It fits DBSCAN with two eps values, reports cluster/noise/core/border counts,
compares with K-Means, and demonstrates the book's KNN workaround for
assigning clusters to new samples.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import KNeighborsClassifier


def summarize_dbscan(name: str, model: DBSCAN, X: np.ndarray, y_true: np.ndarray) -> dict:
    labels = model.labels_
    core_mask = np.zeros(len(X), dtype=bool)
    core_mask[model.core_sample_indices_] = True
    noise_mask = labels == -1
    border_mask = (~core_mask) & (~noise_mask)
    cluster_ids = sorted(set(labels) - {-1})
    ari = adjusted_rand_score(y_true, labels)
    print(f"{name:>13} | clusters={len(cluster_ids):2d} | "
          f"noise={noise_mask.sum():3d} | core={core_mask.sum():3d} | "
          f"border={border_mask.sum():3d} | ARI={ari:.4f}")
    return {
        "name": name,
        "model": model,
        "core_mask": core_mask,
        "border_mask": border_mask,
        "noise_mask": noise_mask,
        "ari": ari,
        "n_clusters": len(cluster_ids),
    }


def plot_results(X: np.ndarray, y_true: np.ndarray, results: list[dict],
                 kmeans_labels: np.ndarray, output_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

    axes[0, 0].scatter(X[:, 0], X[:, 1], c=y_true, s=10, cmap="viridis")
    axes[0, 0].set_title("Ground-truth structure (evaluation only)")

    axes[0, 1].scatter(X[:, 0], X[:, 1], c=kmeans_labels, s=10, cmap="viridis")
    axes[0, 1].set_title("K-Means (k=2)")

    for ax, result in zip(axes[1], results):
        model = result["model"]
        core = result["core_mask"]
        border = result["border_mask"]
        noise = result["noise_mask"]

        # Plot clusters with their own cluster IDs; mark core/border/noise separately.
        labels = model.labels_
        for cluster_id in sorted(set(labels) - {-1}):
            mask = labels == cluster_id
            ax.scatter(X[mask & core, 0], X[mask & core, 1], s=11,
                       label=f"Cluster {cluster_id} core")
            ax.scatter(X[mask & border, 0], X[mask & border, 1], s=19,
                       marker="o", facecolors="none", linewidths=0.8)
        if noise.any():
            ax.scatter(X[noise, 0], X[noise, 1], s=22, marker="x",
                       label="Noise (-1)")
        ax.set_title(f"DBSCAN {result['name']} | ARI={result['ari']:.3f}")
        ax.legend(fontsize=7, loc="best", ncol=2)

    for ax in axes.ravel():
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.2)
    fig.suptitle("DBSCAN: neighborhood radius changes the clustering", fontsize=14)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=Path("lesson_9_9_dbscan_comparison.png"))
    args = parser.parse_args()

    # The labels are retained only for post-fit evaluation/visualization.
    X, y_true = make_moons(n_samples=1000, noise=0.05,
                           random_state=args.random_state)
    print("=== Dataset ===")
    print(f"X shape: {X.shape}")
    print("DBSCAN receives X only; y_true is reserved for post-fit evaluation.\n")

    dbscan_tight = DBSCAN(eps=0.05, min_samples=5).fit(X)
    dbscan_wide = DBSCAN(eps=0.20, min_samples=5).fit(X)

    print("=== DBSCAN summary ===")
    result_tight = summarize_dbscan("eps=0.05", dbscan_tight, X, y_true)
    result_wide = summarize_dbscan("eps=0.20", dbscan_wide, X, y_true)

    print("\n=== K-Means comparison ===")
    kmeans = KMeans(n_clusters=2, n_init=10, random_state=args.random_state)
    kmeans_labels = kmeans.fit_predict(X)
    print(f"K-Means k=2 | inertia={kmeans.inertia_:.4f} | "
          f"ARI={adjusted_rand_score(y_true, kmeans_labels):.4f}")

    # Demonstrate the book's KNN workaround for assigning unseen samples.
    # DBSCAN itself deliberately has no predict() method.
    core_points = dbscan_wide.components_
    core_labels = dbscan_wide.labels_[dbscan_wide.core_sample_indices_]
    knn = KNeighborsClassifier(n_neighbors=50)
    knn.fit(core_points, core_labels)
    X_new = np.array([[-0.5, 0.0], [0.0, 0.5], [1.0, -0.1], [2.0, 1.0]])
    predicted = knn.predict(X_new)
    distances, _ = knn.kneighbors(X_new, n_neighbors=1)
    predicted_with_rejection = predicted.copy()
    predicted_with_rejection[distances.ravel() > 0.2] = -1

    print("\n=== Assigning new samples with KNN (DBSCAN has no predict()) ===")
    print("X_new:")
    print(X_new)
    print("KNN predicted cluster IDs:", predicted)
    print("Nearest-core-point distances:", np.round(distances.ravel(), 3))
    print("After max-distance rejection (threshold=0.2):", predicted_with_rejection)

    plot_results(X, y_true, [result_tight, result_wide], kmeans_labels, args.output)
    print(f"\nSaved plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
