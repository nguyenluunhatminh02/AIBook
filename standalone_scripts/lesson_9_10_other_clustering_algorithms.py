#!/usr/bin/env python3
"""Chapter 9, Lesson 10: a compact comparison of other clustering algorithms.

The experiment uses a synthetic two-moons dataset. Ground-truth labels are
used only for post-fit evaluation (Adjusted Rand Index), never for training.
"""

from __future__ import annotations

import warnings
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import (
    AgglomerativeClustering,
    AffinityPropagation,
    Birch,
    MeanShift,
    SpectralClustering,
    estimate_bandwidth,
)
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import kneighbors_graph


def count_clusters_and_noise(labels: np.ndarray) -> tuple[int, int]:
    unique = set(labels.tolist())
    noise_count = int(np.sum(labels == -1))
    cluster_count = len(unique - {-1})
    return cluster_count, noise_count


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)

    X, y_true = make_moons(n_samples=500, noise=0.06, random_state=42)

    # 1) Agglomerative: bottom-up merging; single linkage helps retain
    #    the chain-like two-moons structure in this illustration.
    agglomerative = AgglomerativeClustering(
        n_clusters=2,
        linkage="single",
    )

    # 2) BIRCH: builds a compact clustering feature tree, then optionally
    #    performs a final global clustering into the requested number.
    birch = Birch(
        threshold=0.15,
        branching_factor=50,
        n_clusters=2,
    )

    # 3) Mean Shift: estimates density modes; bandwidth controls window size.
    bandwidth = estimate_bandwidth(
        X,
        quantile=0.20,
        n_samples=len(X),
        random_state=42,
    )
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise RuntimeError(f"Invalid estimated MeanShift bandwidth: {bandwidth}")
    mean_shift = MeanShift(bandwidth=bandwidth, bin_seeding=True)

    # 4) Affinity Propagation: message passing selects exemplars and
    #    determines the number of clusters from the data/preferences.
    affinity = AffinityPropagation(
        damping=0.75,
        random_state=42,
        max_iter=500,
        convergence_iter=20,
    )

    # 5) Spectral Clustering: build a nearest-neighbor similarity graph,
    #    embed it, then cluster in the embedded space.
    spectral = SpectralClustering(
        n_clusters=2,
        affinity="nearest_neighbors",
        n_neighbors=12,
        assign_labels="kmeans",
        random_state=42,
    )

    models: list[tuple[str, object, Callable[[np.ndarray], np.ndarray]]] = [
        ("Agglomerative\n(single linkage)", agglomerative, lambda x: agglomerative.fit_predict(x)),
        ("BIRCH", birch, lambda x: birch.fit_predict(x)),
        ("Mean Shift", mean_shift, lambda x: mean_shift.fit_predict(x)),
        ("Affinity Propagation", affinity, lambda x: affinity.fit_predict(x)),
        ("Spectral Clustering", spectral, lambda x: spectral.fit_predict(x)),
    ]

    print("=== Dataset ===")
    print(f"X shape: {X.shape}")
    print("Ground-truth labels are reserved for post-fit evaluation only.")
    print(f"Estimated MeanShift bandwidth: {bandwidth:.4f}")
    print("\n=== Algorithm comparison ===")
    print(f"{'Algorithm':<29} {'Clusters':>8} {'Noise':>7} {'ARI':>10}")
    print("-" * 58)

    results: list[tuple[str, np.ndarray, float, int, int]] = []
    for name, _model, fit in models:
        labels = fit(X)
        n_clusters, n_noise = count_clusters_and_noise(labels)
        ari = adjusted_rand_score(y_true, labels)
        results.append((name, labels, ari, n_clusters, n_noise))
        print(f"{name.replace(chr(10), ' '):<29} {n_clusters:>8} {n_noise:>7} {ari:>10.4f}")

    # Plot the original groups and each algorithm's clustering result.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    axes = axes.ravel()

    axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap="viridis", s=13)
    axes[0].set_title("Ground truth (evaluation only)")

    for ax, (name, labels, ari, n_clusters, n_noise) in zip(axes[1:], results):
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=13)
        ax.set_title(
            f"{name.replace(chr(10), ' ')}\n"
            f"clusters={n_clusters}, noise={n_noise}, ARI={ari:.3f}"
        )

    for ax in axes:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.2)

    fig.suptitle("Other Clustering Algorithms on Two Moons", fontsize=16)
    output_path = "/mnt/data/lesson_9_10_other_clustering_algorithms.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"\nSaved plot: {output_path}")


if __name__ == "__main__":
    main()
