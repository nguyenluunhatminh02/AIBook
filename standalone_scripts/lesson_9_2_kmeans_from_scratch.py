"""Lesson 9.2 - Implement K-Means from scratch and compare with scikit-learn.

Run:
    python lesson_9_2_kmeans_from_scratch.py

The clustering algorithm receives X only. Synthetic labels are not used for fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass
class KMeansResult:
    labels: IntArray
    centroids: FloatArray
    inertia: float
    n_iter: int
    centroid_history: list[FloatArray]
    inertia_history: list[float]


def squared_distances(X: FloatArray, centroids: FloatArray) -> FloatArray:
    """Return pairwise squared Euclidean distances (n_samples x n_clusters)."""
    # X[:, None, :] -> (n_samples, 1, n_features)
    # centroids[None, :, :] -> (1, n_clusters, n_features)
    differences = X[:, None, :] - centroids[None, :, :]
    return np.sum(differences**2, axis=2)


def initialize_centroids(X: FloatArray, k: int, seed: int = 42) -> FloatArray:
    """Simple random initialization: choose k distinct observations as centers."""
    if not 1 <= k <= len(X):
        raise ValueError("k must be between 1 and the number of samples")

    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(len(X), size=k, replace=False)
    return X[chosen_indices].copy()


def kmeans_from_scratch(
    X: FloatArray,
    initial_centroids: FloatArray,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> KMeansResult:
    """Lloyd's K-Means algorithm: assign -> update -> repeat."""
    X = np.asarray(X, dtype=np.float64)
    centroids = np.asarray(initial_centroids, dtype=np.float64).copy()

    if X.ndim != 2 or centroids.ndim != 2:
        raise ValueError("X and initial_centroids must be 2D arrays")
    if X.shape[1] != centroids.shape[1]:
        raise ValueError("X and centroids must have the same feature count")

    centroid_history = [centroids.copy()]
    inertia_history: list[float] = []

    for iteration in range(1, max_iter + 1):
        # STEP 1: Assign every sample to its nearest centroid.
        distances = squared_distances(X, centroids)
        labels = np.argmin(distances, axis=1)

        # STEP 2: Move each centroid to the mean of its assigned samples.
        new_centroids = centroids.copy()
        for cluster_id in range(len(centroids)):
            members = X[labels == cluster_id]
            if len(members) > 0:
                new_centroids[cluster_id] = members.mean(axis=0)
            # Empty-cluster handling: retain its previous centroid.

        # The objective after the update, keeping this iteration's assignments.
        updated_differences = X - new_centroids[labels]
        inertia = float(np.sum(updated_differences**2))

        centroid_shift = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        centroid_history.append(centroids.copy())
        inertia_history.append(inertia)

        print(
            f"Iteration {iteration:02d} | "
            f"inertia={inertia:10.4f} | "
            f"centroid_shift={centroid_shift:.8f}"
        )

        if centroid_shift <= tol:
            break

    # Final assignment/inertia must use the final centroids.
    final_labels = np.argmin(squared_distances(X, centroids), axis=1)
    final_differences = X - centroids[final_labels]
    final_inertia = float(np.sum(final_differences**2))

    return KMeansResult(
        labels=final_labels.astype(np.int64),
        centroids=centroids,
        inertia=final_inertia,
        n_iter=iteration,
        centroid_history=centroid_history,
        inertia_history=inertia_history,
    )


def plot_results(
    X: FloatArray,
    labels: IntArray,
    result: KMeansResult,
    initial_centroids: FloatArray,
    output_path: Path,
) -> None:
    """Plot final clusters and the path followed by the centroids."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(X[:, 0], X[:, 1], c=labels, s=22, alpha=0.75)
    axes[0].scatter(
        result.centroids[:, 0], result.centroids[:, 1],
        marker="X", s=240, edgecolor="black", linewidth=1.2,
        label="Final centroids",
    )
    axes[0].set_title("K-Means result (from scratch)")
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    history = np.asarray(result.centroid_history)
    for cluster_id in range(len(initial_centroids)):
        path = history[:, cluster_id, :]
        axes[1].plot(path[:, 0], path[:, 1], marker="o", linewidth=1.8,
                     label=f"Centroid {cluster_id}")
        axes[1].scatter(path[0, 0], path[0, 1], marker="s", s=75)
        axes[1].scatter(path[-1, 0], path[-1, 1], marker="X", s=150,
                        edgecolor="black", linewidth=1.0)
    axes[1].set_title("Centroid movement across iterations")
    axes[1].set_xlabel("Feature 1")
    axes[1].set_ylabel("Feature 2")
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    output_path = Path(__file__).with_name("lesson_9_2_kmeans_iterations.png")

    # Create unlabeled observations for the clustering algorithm.
    X, y_for_evaluation_only = make_blobs(
        n_samples=450,
        centers=3,
        cluster_std=[0.85, 1.0, 0.75],
        random_state=42,
    )
    X = X.astype(np.float64)

    k = 3
    initial_centroids = initialize_centroids(X, k=k, seed=4)

    print("=== K-Means from scratch ===")
    print(f"X shape: {X.shape}")
    print(f"Number of clusters (k): {k}")
    print("Initial centroids:")
    print(np.round(initial_centroids, 3))
    print("\nIteration log:")

    result = kmeans_from_scratch(
        X,
        initial_centroids=initial_centroids,
        max_iter=100,
        tol=1e-6,
    )

    print("\n=== Final result (from scratch) ===")
    print(f"Iterations: {result.n_iter}")
    print("Centroids:")
    print(np.round(result.centroids, 3))
    print(f"Inertia: {result.inertia:.6f}")

    print("\n=== Compare with scikit-learn ===")
    sklearn_model = KMeans(
        n_clusters=k,
        init=initial_centroids,
        n_init=1,
        algorithm="lloyd",
        max_iter=100,
        tol=1e-4,
    )
    sklearn_labels = sklearn_model.fit_predict(X)
    print(f"scikit-learn iterations: {sklearn_model.n_iter_}")
    print(f"scikit-learn inertia: {sklearn_model.inertia_:.6f}")
    print(f"Absolute inertia difference: {abs(result.inertia - sklearn_model.inertia_):.10f}")
    print(
        "Adjusted Rand Index (two implementations): "
        f"{adjusted_rand_score(result.labels, sklearn_labels):.6f}"
    )
    print(
        "Adjusted Rand Index (evaluation only; never used for fitting): "
        f"{adjusted_rand_score(y_for_evaluation_only, result.labels):.6f}"
    )

    plot_results(X, result.labels, result, initial_centroids, output_path)
    print(f"\nSaved plot: {output_path}")


if __name__ == "__main__":
    main()
