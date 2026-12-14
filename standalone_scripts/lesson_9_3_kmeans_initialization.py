"""Chapter 9, Lesson 3: K-Means initialization and local optima.

Run:
    python lesson_9_3_kmeans_initialization.py

The experiment compares:
1) A deliberately unlucky random initialization (one restart).
2) A small, transparent implementation of the K-Means++ seeding idea.
3) Scikit-Learn K-Means++ with multiple restarts.

Only X is used for fitting. The generated y values are not passed to a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

FloatArray = NDArray[np.float64]


def kmeans_plus_plus_init(
    X: FloatArray,
    n_clusters: int,
    rng: np.random.Generator,
) -> Tuple[FloatArray, list[int]]:
    """Select initial centroids using the basic K-Means++ probability rule.

    First center: uniformly random sample.
    Later centers: sample proportional to squared distance from the
    nearest center already selected.
    """
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X must be a non-empty 2D array")
    if not 1 <= n_clusters <= len(X):
        raise ValueError("n_clusters must be between 1 and len(X)")

    selected_indices = [int(rng.integers(len(X)))]

    while len(selected_indices) < n_clusters:
        chosen = X[np.asarray(selected_indices)]
        squared_distances = np.sum(
            (X[:, np.newaxis, :] - chosen[np.newaxis, :, :]) ** 2,
            axis=2,
        )
        closest_squared_distance = np.min(squared_distances, axis=1)

        # Already-selected samples have distance 0, so they have probability 0.
        total = float(closest_squared_distance.sum())
        if total <= 0:
            # Degenerate case: all points coincide (or are already covered).
            remaining = [i for i in range(len(X)) if i not in selected_indices]
            selected_indices.append(int(rng.choice(remaining)))
            continue

        probabilities = closest_squared_distance / total
        next_index = int(rng.choice(len(X), p=probabilities))
        selected_indices.append(next_index)

    return X[np.asarray(selected_indices)].copy(), selected_indices


def main() -> None:
    output_path = Path(__file__).with_name("lesson_9_3_initialization_comparison.png")

    # Five compact groups, arranged to make a poor initialization visible.
    centers = np.array(
        [[-3.0, 3.0], [-3.0, 2.0], [-3.0, 1.0], [-1.0, 2.0], [0.0, 2.0]],
        dtype=np.float64,
    )
    X, _y_true = make_blobs(
        n_samples=[100, 100, 100, 100, 100],
        centers=centers,
        cluster_std=[0.28, 0.28, 0.28, 0.32, 0.32],
        random_state=42,
    )

    k = 5

    # An intentionally unlucky random initialization found by experiment.
    random_bad = KMeans(
        n_clusters=k,
        init="random",
        n_init=1,
        random_state=70,
        algorithm="lloyd",
    ).fit(X)

    # Our simple K-Means++ seeding implementation, followed by Lloyd's updates.
    initial_centers, chosen_indices = kmeans_plus_plus_init(
        X, k, np.random.default_rng(42)
    )
    custom_kpp = KMeans(
        n_clusters=k,
        init=initial_centers,
        n_init=1,
        algorithm="lloyd",
    ).fit(X)

    # Scikit-Learn's built-in K-Means++ plus 10 independent restarts.
    robust_model = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        random_state=42,
        algorithm="lloyd",
    ).fit(X)

    models = [
        ("Random init · 1 run", random_bad),
        ("K-Means++ seed · 1 run", custom_kpp),
        ("K-Means++ · 10 runs", robust_model),
    ]

    print("=== Dataset ===")
    print(f"X shape: {X.shape}")
    print(f"Number of clusters (k): {k}")
    print("Training uses X only; the generated blob IDs are not passed to K-Means.")

    print("\n=== K-Means++ initialization (implemented with NumPy) ===")
    print(f"Selected sample indices: {chosen_indices}")
    print("Initial centroids:")
    print(np.round(initial_centers, 3))

    print("\n=== Model comparison ===")
    for name, model in models:
        print(
            f"{name:25s} | inertia={model.inertia_:10.4f} "
            f"| iterations={model.n_iter_:2d}"
        )

    improvement = (random_bad.inertia_ - robust_model.inertia_) / random_bad.inertia_ * 100
    print(f"\nInertia reduction vs unlucky random initialization: {improvement:.2f}%")
    print("Note: a lower inertia is better for this fixed k and dataset.")

    # Draw the final clusters and their learned centroids.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, (name, model) in zip(axes, models):
        ax.scatter(
            X[:, 0], X[:, 1],
            c=model.labels_,
            cmap="tab10",
            s=16,
            alpha=0.75,
        )
        ax.scatter(
            model.cluster_centers_[:, 0],
            model.cluster_centers_[:, 1],
            marker="X",
            s=190,
            c="black",
            edgecolors="white",
            linewidths=1.2,
            label="Centroids",
        )
        ax.set_title(f"{name}\nInertia = {model.inertia_:.1f}")
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")

    fig.suptitle("Same data and k=5, different centroid initialization", fontsize=14)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {output_path}")


if __name__ == "__main__":
    main()
