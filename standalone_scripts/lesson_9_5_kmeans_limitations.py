"""Chapter 9, Lesson 5: K-Means limitations.

The generated ground-truth labels are used only for post-training evaluation
(Adjusted Rand Index); they are never passed to K-Means, GMM, or DBSCAN.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_circles, make_moons
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).resolve().parent


def make_ellipsoidal_blobs(random_state: int = RANDOM_STATE):
    """Create three clusters with different elliptical shapes and densities."""
    rng = np.random.default_rng(random_state)
    means = [(-4.0, 0.0), (0.0, 0.0), (4.0, 0.5)]
    covariances = [
        np.array([[1.25, 0.72], [0.72, 0.65]]),
        np.array([[0.32, -0.12], [-0.12, 1.75]]),
        np.array([[1.05, -0.42], [-0.42, 0.30]]),
    ]
    sizes = [260, 220, 180]
    parts = [rng.multivariate_normal(mean, cov, size=n)
             for mean, cov, n in zip(means, covariances, sizes)]
    X = np.vstack(parts)
    y = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])
    return X, y


def fit_and_evaluate(X, y_true, model):
    labels = model.fit_predict(X) if hasattr(model, "fit_predict") else model.fit(X).predict(X)
    ari = adjusted_rand_score(y_true, labels)
    return labels, ari


def plot_dataset(ax, X, labels, title):
    ax.scatter(X[:, 0], X[:, 1], c=labels, s=12, cmap="tab10", alpha=0.8,
               linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    # Dataset A: three ellipsoidal clusters with different shapes/densities.
    X_ell, y_ell = make_ellipsoidal_blobs()
    km_ell = KMeans(n_clusters=3, n_init=20, random_state=RANDOM_STATE)
    gmm_ell = GaussianMixture(n_components=3, covariance_type="full",
                              n_init=5, random_state=RANDOM_STATE)
    labels_km_ell, ari_km_ell = fit_and_evaluate(X_ell, y_ell, km_ell)
    labels_gmm_ell, ari_gmm_ell = fit_and_evaluate(X_ell, y_ell, gmm_ell)

    # Dataset B: two interleaving moons. K-Means' centroid-based partitions
    # are a poor geometric match; DBSCAN can follow locally dense regions.
    X_moon, y_moon = make_moons(n_samples=600, noise=0.06,
                                random_state=RANDOM_STATE)
    km_moon = KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE)
    db_moon = DBSCAN(eps=0.18, min_samples=5)
    labels_km_moon, ari_km_moon = fit_and_evaluate(X_moon, y_moon, km_moon)
    labels_db_moon, ari_db_moon = fit_and_evaluate(X_moon, y_moon, db_moon)

    # Dataset C: concentric circles; another non-convex shape example.
    X_circle, y_circle = make_circles(n_samples=600, factor=0.42, noise=0.045,
                                      random_state=RANDOM_STATE)
    km_circle = KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE)
    db_circle = DBSCAN(eps=0.12, min_samples=5)
    labels_km_circle, ari_km_circle = fit_and_evaluate(X_circle, y_circle, km_circle)
    labels_db_circle, ari_db_circle = fit_and_evaluate(X_circle, y_circle, db_circle)

    print("=== Dataset A: Ellipsoidal clusters ===")
    print(f"X shape: {X_ell.shape}; clusters: 3")
    print(f"K-Means | inertia={km_ell.inertia_:.2f} | ARI={ari_km_ell:.4f}")
    print(f"GMM full covariance | lower bound={gmm_ell.lower_bound_:.4f} | ARI={ari_gmm_ell:.4f}")
    print("\n=== Dataset B: Two moons ===")
    print(f"X shape: {X_moon.shape}; clusters: 2")
    print(f"K-Means | inertia={km_moon.inertia_:.2f} | ARI={ari_km_moon:.4f}")
    print(f"DBSCAN | clusters={len(set(labels_db_moon)) - (1 if -1 in labels_db_moon else 0)} "
          f"| noise={(labels_db_moon == -1).sum()} | ARI={ari_db_moon:.4f}")
    print("\n=== Dataset C: Concentric circles ===")
    print(f"X shape: {X_circle.shape}; clusters: 2")
    print(f"K-Means | inertia={km_circle.inertia_:.2f} | ARI={ari_km_circle:.4f}")
    print(f"DBSCAN | clusters={len(set(labels_db_circle)) - (1 if -1 in labels_db_circle else 0)} "
          f"| noise={(labels_db_circle == -1).sum()} | ARI={ari_db_circle:.4f}")
    print("\nNote: ARI is computed after fitting only; y_true is never passed to the models.")

    fig, axes = plt.subplots(3, 3, figsize=(12, 11))
    plot_dataset(axes[0, 0], X_ell, y_ell, "Ellipsoids: generated groups")
    plot_dataset(axes[0, 1], X_ell, labels_km_ell, "Ellipsoids: K-Means")
    plot_dataset(axes[0, 2], X_ell, labels_gmm_ell, "Ellipsoids: GMM (full covariance)")

    plot_dataset(axes[1, 0], X_moon, y_moon, "Two moons: generated groups")
    plot_dataset(axes[1, 1], X_moon, labels_km_moon, "Two moons: K-Means")
    plot_dataset(axes[1, 2], X_moon, labels_db_moon, "Two moons: DBSCAN")

    plot_dataset(axes[2, 0], X_circle, y_circle, "Circles: generated groups")
    plot_dataset(axes[2, 1], X_circle, labels_km_circle, "Circles: K-Means")
    plot_dataset(axes[2, 2], X_circle, labels_db_circle, "Circles: DBSCAN")

    fig.suptitle("Where centroid-based K-Means struggles", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    plot_path = OUTPUT_DIR / "lesson_9_5_kmeans_limitations.png"
    fig.savefig(plot_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved plot: {plot_path}")


if __name__ == "__main__":
    main()
