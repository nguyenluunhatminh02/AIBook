#!/usr/bin/env python3
"""Chapter 9, Lesson 4: choosing K with inertia, elbow, and silhouette."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score, silhouette_samples


def main() -> None:
    # Unlabeled feature matrix for training. y_true is deliberately not used.
    X, y_true = make_blobs(
        n_samples=600,
        centers=5,
        cluster_std=[1.0, 1.0, 1.0, 1.0, 1.0],
        random_state=42,
    )

    k_values = range(2, 11)
    inertias: list[float] = []
    silhouettes: list[float] = []
    fitted_models: dict[int, KMeans] = {}

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            random_state=42,
        )
        labels = model.fit_predict(X)
        inertias.append(float(model.inertia_))
        silhouettes.append(float(silhouette_score(X, labels)))
        fitted_models[k] = model

    best_silhouette_k = list(k_values)[int(np.argmax(silhouettes))]

    print("=== Dataset ===")
    print(f"X shape: {X.shape}")
    print("Training uses X only; no true labels are passed to K-Means.")
    print("\n=== Metrics by k ===")
    print(f"{'k':>3} | {'Inertia':>12} | {'Silhouette':>11}")
    print("-" * 34)
    for k, inertia, score in zip(k_values, inertias, silhouettes):
        print(f"{k:>3} | {inertia:>12.3f} | {score:>11.4f}")

    print("\n=== Interpretation ===")
    print(f"Highest mean silhouette score in this sweep: k={best_silhouette_k}")
    print("Use the elbow curve as a coarse visual heuristic, not an automatic proof.")

    # Plot 1: inertia and silhouette scores against k.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(list(k_values), inertias, marker="o")
    axes[0].set_title("Inertia vs. number of clusters")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (lower is better for fixed k)")
    axes[0].set_xticks(list(k_values))
    axes[0].grid(alpha=0.25)

    axes[1].plot(list(k_values), silhouettes, marker="o")
    axes[1].axvline(best_silhouette_k, linestyle="--", label=f"Best mean silhouette: k={best_silhouette_k}")
    axes[1].set_title("Silhouette score vs. number of clusters")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Mean silhouette score (higher is better)")
    axes[1].set_xticks(list(k_values))
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig("/mnt/data/lesson_9_4_elbow_silhouette.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: silhouette diagram for selected candidate k values.
    candidate_ks = [3, 4, 5, 6]
    fig, axes = plt.subplots(1, len(candidate_ks), figsize=(16, 5), sharey=True)
    for ax, k in zip(axes, candidate_ks):
        labels = fitted_models[k].labels_
        sample_scores = silhouette_samples(X, labels)
        y_lower = 10
        for cluster_id in range(k):
            cluster_values = np.sort(sample_scores[labels == cluster_id])
            size = len(cluster_values)
            y_upper = y_lower + size
            ax.fill_betweenx(
                np.arange(y_lower, y_upper),
                0,
                cluster_values,
                alpha=0.7,
            )
            y_lower = y_upper + 10
        mean_score = silhouettes[k - 2]
        ax.axvline(mean_score, linestyle="--", linewidth=1)
        ax.set_title(f"k={k}\nmean={mean_score:.3f}")
        ax.set_xlabel("Silhouette coefficient")
        ax.set_xlim(-0.2, 1.0)
        ax.set_xticks([0, 0.5, 1.0])
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_ylabel("Samples grouped by cluster")
    fig.suptitle("Silhouette diagrams for candidate k values", y=1.02)
    fig.tight_layout()
    fig.savefig("/mnt/data/lesson_9_4_silhouette_diagrams.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved plots:")
    print("- /mnt/data/lesson_9_4_elbow_silhouette.png")
    print("- /mnt/data/lesson_9_4_silhouette_diagrams.png")


if __name__ == "__main__":
    main()
