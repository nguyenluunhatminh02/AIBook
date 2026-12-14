"""Generate solutions and visualizations for Lesson 9.2: K-Means from Scratch.

Run:
    python generate_solutions.py

Outputs:
    lesson_9_2_solutions.json
    outputs/lesson_9_2_inertia_curve.png
    outputs/lesson_9_2_centroid_path.png
    outputs/lesson_9_2_scratch_vs_sklearn.png
    outputs/lesson_9_2_init_comparison.png
    outputs/lesson_9_2_k_sweep.png
    outputs/lesson_9_2_limitations.png
    outputs/lesson_9_2_metrics.csv
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
HERE = Path(__file__).resolve().parent


def squared_distances(X: FloatArray, centroids: FloatArray) -> FloatArray:
    differences = X[:, None, :] - centroids[None, :, :]
    return np.sum(differences ** 2, axis=2)


def initialize_centroids_random(X: FloatArray, k: int, seed: int = 42) -> FloatArray:
    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(len(X), size=k, replace=False)
    return X[chosen_indices].copy()


def kmeans_from_scratch(
    X: FloatArray,
    initial_centroids: FloatArray,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict:
    X = np.asarray(X, dtype=np.float64)
    centroids = np.asarray(initial_centroids, dtype=np.float64).copy()
    centroid_history = [centroids.copy()]
    inertia_history: list[float] = []
    n_iter = 0

    for iteration in range(1, max_iter + 1):
        distances = squared_distances(X, centroids)
        labels = np.argmin(distances, axis=1)
        new_centroids = centroids.copy()
        for cluster_id in range(len(centroids)):
            members = X[labels == cluster_id]
            if len(members) > 0:
                new_centroids[cluster_id] = members.mean(axis=0)
        updated_differences = X - new_centroids[labels]
        inertia = float(np.sum(updated_differences ** 2))
        centroid_shift = float(np.linalg.norm(new_centroids - centroids))
        centroids = new_centroids
        centroid_history.append(centroids.copy())
        inertia_history.append(inertia)
        n_iter = iteration
        if centroid_shift <= tol:
            break

    final_labels = np.argmin(squared_distances(X, centroids), axis=1)
    final_differences = X - centroids[final_labels]
    final_inertia = float(np.sum(final_differences ** 2))

    return {
        "labels": final_labels.astype(np.int64).tolist(),
        "centroids": centroids.tolist(),
        "inertia": final_inertia,
        "n_iter": n_iter,
        "centroid_history": [c.tolist() for c in centroid_history],
        "inertia_history": inertia_history,
    }


def main() -> None:
    # ====================================================================
    # Section 9.1: K-Means on make_blobs(500, 3) without labels
    # ====================================================================
    print("=" * 60)
    print("SECTION 9.1: K-Means on make_blobs(500, 3) without labels")
    print("=" * 60)

    X, y_true = make_blobs(
        n_samples=500,
        centers=3,
        cluster_std=[1.0, 1.2, 0.8],
        random_state=42,
    )
    X = X.astype(np.float64)

    kmeans_basic = KMeans(
        n_clusters=3, init="k-means++", n_init=10, random_state=42, max_iter=300,
    )
    labels_basic = kmeans_basic.fit_predict(X)
    ari_basic = adjusted_rand_score(y_true, labels_basic)
    cluster_sizes_basic = [int(np.sum(labels_basic == i)) for i in range(3)]

    print(f"X shape: {X.shape}")
    print(f"True labels (evaluation only): {np.bincount(y_true)}")
    print(f"Discovered cluster sizes: {cluster_sizes_basic}")
    print(f"Inertia: {kmeans_basic.inertia_:.4f}")
    print(f"ARI (post-fit evaluation): {ari_basic:.4f}")
    print(f"Centroids:\n{np.round(kmeans_basic.cluster_centers_, 3)}")

    # ====================================================================
    # Section 9.2: Lloyd's algorithm from scratch + compare with sklearn
    # ====================================================================
    print("\n" + "=" * 60)
    print("SECTION 9.2: Lloyd's algorithm from scratch + sklearn comparison")
    print("=" * 60)

    k = 3
    initial_centroids = initialize_centroids_random(X, k=k, seed=4)
    print(f"\nInitial centroids (seed=4):\n{np.round(initial_centroids, 3)}")

    result_scratch = kmeans_from_scratch(
        X, initial_centroids=initial_centroids, max_iter=100, tol=1e-6,
    )
    print(f"\nFrom scratch:")
    print(f"  Iterations: {result_scratch['n_iter']}")
    print(f"  Inertia: {result_scratch['inertia']:.4f}")
    print(f"  Centroids:\n{np.round(result_scratch['centroids'], 3)}")
    print(f"  Inertia history (first 10): {result_scratch['inertia_history'][:10]}")

    sklearn_model = KMeans(
        n_clusters=k, init=initial_centroids, n_init=1,
        algorithm="lloyd", max_iter=100, tol=1e-4,
    )
    labels_sklearn = sklearn_model.fit_predict(X)
    inertia_abs_diff = abs(result_scratch['inertia'] - sklearn_model.inertia_)
    ari_scratch_vs_sklearn = adjusted_rand_score(result_scratch['labels'], labels_sklearn)

    print(f"\nscikit-learn:")
    print(f"  Iterations: {sklearn_model.n_iter_}")
    print(f"  Inertia: {sklearn_model.inertia_:.4f}")
    print(f"  Absolute inertia difference: {inertia_abs_diff:.10f}")
    print(f"  ARI (scratch vs sklearn): {ari_scratch_vs_sklearn:.4f}")

    # ====================================================================
    # Section 9.3: 3 initializations - random vs K-Means++
    # ====================================================================
    print("\n" + "=" * 60)
    print("SECTION 9.3: Initialization comparison (random vs K-Means++)")
    print("=" * 60)

    init_bad = initialize_centroids_random(X, k=3, seed=70)
    kmeans_bad = KMeans(n_clusters=3, init=init_bad, n_init=1, random_state=70, max_iter=300)
    labels_bad = kmeans_bad.fit_predict(X)
    ari_bad = adjusted_rand_score(y_true, labels_bad)

    kmeans_pp_single = KMeans(
        n_clusters=3, init="k-means++", n_init=1, random_state=42, max_iter=300,
    )
    labels_pp_single = kmeans_pp_single.fit_predict(X)
    ari_pp_single = adjusted_rand_score(y_true, labels_pp_single)

    kmeans_pp_10 = KMeans(
        n_clusters=3, init="k-means++", n_init=10, random_state=42, max_iter=300,
    )
    labels_pp_10 = kmeans_pp_10.fit_predict(X)
    ari_pp_10 = adjusted_rand_score(y_true, labels_pp_10)

    print(f"\nBad random seed=70:")
    print(f"  Inertia: {kmeans_bad.inertia_:.4f}")
    print(f"  ARI: {ari_bad:.4f}")
    print(f"  Initial centroids:\n{np.round(init_bad, 3)}")

    print(f"\nK-Means++ single run (seed=42):")
    print(f"  Inertia: {kmeans_pp_single.inertia_:.4f}")
    print(f"  ARI: {ari_pp_single:.4f}")

    print(f"\nK-Means++ 10 runs (seed=42):")
    print(f"  Inertia: {kmeans_pp_10.inertia_:.4f}")
    print(f"  ARI: {ari_pp_10:.4f}")

    initial_inertia_global = float(np.sum((X - X.mean(axis=0)) ** 2))
    inertia_reduction_pct = (1 - kmeans_pp_10.inertia_ / initial_inertia_global) * 100
    print(f"\nInertia reduction vs global mean: {inertia_reduction_pct:.2f}%")

    # ====================================================================
    # Section 9.4: Sweep k=2..10 with inertia + silhouette
    # ====================================================================
    print("\n" + "=" * 60)
    print("SECTION 9.4: Sweep k=2..10 with inertia + silhouette")
    print("=" * 60)

    k_values = list(range(2, 11))
    inertias = []
    silhouettes = []
    silhouettes_by_k = {}

    for k_val in k_values:
        kmeans_sweep = KMeans(
            n_clusters=k_val, init="k-means++", n_init=10,
            random_state=42, max_iter=300,
        )
        labels_sweep = kmeans_sweep.fit_predict(X)
        inertias.append(kmeans_sweep.inertia_)
        sil_score = silhouette_score(X, labels_sweep)
        silhouettes.append(sil_score)
        silhouettes_by_k[k_val] = {
            "inertia": round(kmeans_sweep.inertia_, 4),
            "silhouette": round(sil_score, 4),
            "sample_silhouettes": [
                round(float(s), 4) for s in silhouette_samples(X, labels_sweep)
            ],
        }
        print(f"k={k_val:2d}: inertia={kmeans_sweep.inertia_:10.2f}, silhouette={sil_score:.4f}")

    best_k_idx = int(np.argmax(silhouettes))
    best_silhouette_k = k_values[best_k_idx]
    print(f"\nBest k by silhouette: {best_silhouette_k} (silhouette={silhouettes[best_k_idx]:.4f})")

    # ====================================================================
    # Section 9.5: Three datasets - K-Means vs GMM/DBSCAN
    # ====================================================================
    print("\n" + "=" * 60)
    print("SECTION 9.5: K-Means limitations - three datasets")
    print("=" * 60)

    # Dataset 1: Ellipsoidal blobs (K-Means vs GMM)
    # Anisotropic transformation so K-Means' spherical assumption fails
    # while GMM (full covariance) still fits the elongated shapes.
    X_ellipsoid, y_ellipsoid = make_blobs(
        n_samples=300, centers=3, cluster_std=1.0, random_state=170,
    )
    X_ellipsoid = np.dot(X_ellipsoid, [[0.6, -0.64], [-0.40, 0.85]])

    kmeans_ell = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
    labels_kmeans_ell = kmeans_ell.fit_predict(X_ellipsoid)
    ari_kmeans_ell = adjusted_rand_score(y_ellipsoid, labels_kmeans_ell)

    gmm_ell = GaussianMixture(n_components=3, covariance_type="full", random_state=42, n_init=5)
    labels_gmm_ell = gmm_ell.fit_predict(X_ellipsoid)
    ari_gmm_ell = adjusted_rand_score(y_ellipsoid, labels_gmm_ell)

    print(f"\nEllipsoidal blobs:")
    print(f"  K-Means ARI: {ari_kmeans_ell:.4f}")
    print(f"  GMM ARI: {ari_gmm_ell:.4f}")

    # Dataset 2: Two moons (K-Means vs DBSCAN)
    X_moons, y_moons = make_moons(n_samples=300, noise=0.05, random_state=42)

    kmeans_moons = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
    labels_kmeans_moons = kmeans_moons.fit_predict(X_moons)
    ari_kmeans_moons = adjusted_rand_score(y_moons, labels_kmeans_moons)

    dbscan_moons = DBSCAN(eps=0.3, min_samples=5)
    labels_dbscan_moons = dbscan_moons.fit_predict(X_moons)
    ari_dbscan_moons = adjusted_rand_score(y_moons, labels_dbscan_moons)

    print(f"\nTwo moons:")
    print(f"  K-Means ARI: {ari_kmeans_moons:.4f}")
    print(f"  DBSCAN ARI: {ari_dbscan_moons:.4f}")
    print(f"  DBSCAN noise points: {int(np.sum(labels_dbscan_moons == -1))}")

    # Dataset 3: Concentric circles (K-Means vs DBSCAN)
    X_circles, y_circles = make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=42)

    kmeans_circles = KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=42)
    labels_kmeans_circles = kmeans_circles.fit_predict(X_circles)
    ari_kmeans_circles = adjusted_rand_score(y_circles, labels_kmeans_circles)

    dbscan_circles = DBSCAN(eps=0.2, min_samples=5)
    labels_dbscan_circles = dbscan_circles.fit_predict(X_circles)
    ari_dbscan_circles = adjusted_rand_score(y_circles, labels_dbscan_circles)

    print(f"\nConcentric circles:")
    print(f"  K-Means ARI: {ari_kmeans_circles:.4f}")
    print(f"  DBSCAN ARI: {ari_dbscan_circles:.4f}")
    print(f"  DBSCAN noise points: {int(np.sum(labels_dbscan_circles == -1))}")

    # ====================================================================
    # Assemble JSON
    # ====================================================================
    print("\n" + "=" * 60)
    print("Assembling JSON...")
    print("=" * 60)

    points = [
        [round(float(X[i, 0]), 4), round(float(X[i, 1]), 4), int(y_true[i])]
        for i in range(len(X))
    ]
    points_ellipsoid = [
        [round(float(X_ellipsoid[i, 0]), 4), round(float(X_ellipsoid[i, 1]), 4), int(y_ellipsoid[i])]
        for i in range(len(X_ellipsoid))
    ]
    points_moons = [
        [round(float(X_moons[i, 0]), 4), round(float(X_moons[i, 1]), 4), int(y_moons[i])]
        for i in range(len(X_moons))
    ]
    points_circles = [
        [round(float(X_circles[i, 0]), 4), round(float(X_circles[i, 1]), 4), int(y_circles[i])]
        for i in range(len(X_circles))
    ]

    payload = {
        "meta": {
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "k": k,
            "random_state": 42,
            "initial_seed": 4,
            "bad_seed": 70,
        },
        "section_9_1": {
            "points": points,
            "true_labels": y_true.tolist(),
            "discovered_labels": labels_basic.tolist(),
            "centroids": [[round(c[0], 4), round(c[1], 4)] for c in kmeans_basic.cluster_centers_],
            "inertia": round(kmeans_basic.inertia_, 4),
            "cluster_sizes": cluster_sizes_basic,
            "ari_post_fit": round(ari_basic, 4),
        },
        "section_9_2": {
            "initial_centroids": [[round(c[0], 4), round(c[1], 4)] for c in initial_centroids],
            "scratch": {
                "labels": result_scratch['labels'],
                "centroids": [[round(c[0], 4), round(c[1], 4)] for c in result_scratch['centroids']],
                "inertia": round(result_scratch['inertia'], 4),
                "n_iter": result_scratch['n_iter'],
                "centroid_history": [
                    [[round(c[0], 4), round(c[1], 4)] for c in step]
                    for step in result_scratch['centroid_history']
                ],
                "inertia_history": [round(i, 4) for i in result_scratch['inertia_history']],
            },
            "sklearn": {
                "labels": labels_sklearn.tolist(),
                "centroids": [[round(c[0], 4), round(c[1], 4)] for c in sklearn_model.cluster_centers_],
                "inertia": round(sklearn_model.inertia_, 4),
                "n_iter": int(sklearn_model.n_iter_),
                "inertia_abs_diff": round(inertia_abs_diff, 10),
                "ari_scratch_vs_sklearn": round(ari_scratch_vs_sklearn, 4),
            },
        },
        "section_9_3": {
            "bad_random": {
                "seed": 70,
                "initial_centroids": [[round(c[0], 4), round(c[1], 4)] for c in init_bad],
                "inertia": round(kmeans_bad.inertia_, 4),
                "ari": round(ari_bad, 4),
                "labels": labels_bad.tolist(),
            },
            "kmeanspp_single": {
                "seed": 42,
                "inertia": round(kmeans_pp_single.inertia_, 4),
                "ari": round(ari_pp_single, 4),
                "labels": labels_pp_single.tolist(),
                "centroids": [[round(c[0], 4), round(c[1], 4)] for c in kmeans_pp_single.cluster_centers_],
            },
            "kmeanspp_10runs": {
                "seed": 42,
                "n_init": 10,
                "inertia": round(kmeans_pp_10.inertia_, 4),
                "ari": round(ari_pp_10, 4),
                "labels": labels_pp_10.tolist(),
                "centroids": [[round(c[0], 4), round(c[1], 4)] for c in kmeans_pp_10.cluster_centers_],
                "inertia_reduction_pct": round(inertia_reduction_pct, 2),
                "initial_inertia_global": round(initial_inertia_global, 4),
            },
        },
        "section_9_4": {
            "k_values": k_values,
            "inertias": [round(i, 4) for i in inertias],
            "silhouettes": [round(s, 4) for s in silhouettes],
            "best_silhouette_k": best_silhouette_k,
            "best_silhouette_value": round(silhouettes[best_k_idx], 4),
            "silhouettes_by_k": silhouettes_by_k,
        },
        "section_9_5": {
            "ellipsoidal": {
                "points": points_ellipsoid,
                "true_labels": y_ellipsoid.tolist(),
                "kmeans_labels": labels_kmeans_ell.tolist(),
                "gmm_labels": labels_gmm_ell.tolist(),
                "kmeans_ari": round(ari_kmeans_ell, 4),
                "gmm_ari": round(ari_gmm_ell, 4),
            },
            "two_moons": {
                "points": points_moons,
                "true_labels": y_moons.tolist(),
                "kmeans_labels": labels_kmeans_moons.tolist(),
                "dbscan_labels": labels_dbscan_moons.tolist(),
                "kmeans_ari": round(ari_kmeans_moons, 4),
                "dbscan_ari": round(ari_dbscan_moons, 4),
                "dbscan_noise_count": int(np.sum(labels_dbscan_moons == -1)),
            },
            "concentric_circles": {
                "points": points_circles,
                "true_labels": y_circles.tolist(),
                "kmeans_labels": labels_kmeans_circles.tolist(),
                "dbscan_labels": labels_dbscan_circles.tolist(),
                "kmeans_ari": round(ari_kmeans_circles, 4),
                "dbscan_ari": round(ari_dbscan_circles, 4),
                "dbscan_noise_count": int(np.sum(labels_dbscan_circles == -1)),
            },
        },
    }

    out_json = HERE / "lesson_9_2_solutions.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_json} ({out_json.stat().st_size} bytes)")

    # ====================================================================
    # Generate plots
    # ====================================================================
    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)

    # Plot 1: Inertia curve (section 9.2)
    fig, ax = plt.subplots(figsize=(10, 5))
    iterations = range(1, len(result_scratch['inertia_history']) + 1)
    ax.plot(iterations, result_scratch['inertia_history'], marker='o', linewidth=2,
            color='#1f77b4', markersize=6, label='From scratch')
    ax.axhline(y=sklearn_model.inertia_, color='#ff7f0e', linestyle='--', linewidth=1.5,
               label=f'scikit-learn final: {sklearn_model.inertia_:.2f}')
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Inertia (sum of squared distances)")
    ax.set_title("K-Means Convergence: Inertia vs Iteration")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "lesson_9_2_inertia_curve.png", dpi=140)
    plt.close(fig)

    # Plot 2: Centroid path (section 9.2)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', s=20, alpha=0.6,
               edgecolors='white', linewidths=0.3)
    history = np.array(result_scratch['centroid_history'])
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    for cluster_id in range(k):
        path = history[:, cluster_id, :]
        ax.plot(path[:, 0], path[:, 1], marker='o', linewidth=2, color=colors[cluster_id],
                label=f'Centroid {cluster_id}', markersize=5)
        ax.scatter(path[0, 0], path[0, 1], marker='s', s=100, color=colors[cluster_id],
                   edgecolors='black', linewidths=1.5, zorder=5)
        ax.scatter(path[-1, 0], path[-1, 1], marker='X', s=200, color=colors[cluster_id],
                   edgecolors='black', linewidths=1.5, zorder=5)
    ax.set_xlabel("Feature 0")
    ax.set_ylabel("Feature 1")
    ax.set_title("Centroid Movement Across Iterations (K-Means from scratch)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "lesson_9_2_centroid_path.png", dpi=140)
    plt.close(fig)

    # Plot 3: Scratch vs sklearn comparison (section 9.2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', s=20, alpha=0.7,
                    edgecolors='white', linewidths=0.3)
    axes[0].set_title("Ground Truth (evaluation only)")
    axes[0].set_xlabel("Feature 0")
    axes[0].set_ylabel("Feature 1")
    axes[0].grid(alpha=0.2)

    axes[1].scatter(X[:, 0], X[:, 1], c=result_scratch['labels'], cmap='tab10', s=20,
                    alpha=0.7, edgecolors='white', linewidths=0.3)
    axes[1].scatter(np.array(result_scratch['centroids'])[:, 0],
                    np.array(result_scratch['centroids'])[:, 1],
                    marker='X', s=200, edgecolors='black', linewidths=1.5, label='Centroids')
    axes[1].set_title(f"From Scratch (inertia={result_scratch['inertia']:.2f})")
    axes[1].set_xlabel("Feature 0")
    axes[1].set_ylabel("Feature 1")
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    axes[2].scatter(X[:, 0], X[:, 1], c=labels_sklearn, cmap='tab10', s=20,
                    alpha=0.7, edgecolors='white', linewidths=0.3)
    axes[2].scatter(sklearn_model.cluster_centers_[:, 0], sklearn_model.cluster_centers_[:, 1],
                    marker='X', s=200, edgecolors='black', linewidths=1.5, label='Centroids')
    axes[2].set_title(f"scikit-learn (inertia={sklearn_model.inertia_:.2f})")
    axes[2].set_xlabel("Feature 0")
    axes[2].set_ylabel("Feature 1")
    axes[2].legend()
    axes[2].grid(alpha=0.2)

    fig.suptitle("K-Means: From Scratch vs scikit-learn", fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_dir / "lesson_9_2_scratch_vs_sklearn.png", dpi=140)
    plt.close(fig)

    # Plot 4: Initialization comparison (section 9.3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    datasets = [
        (labels_bad, ari_bad, f"Bad Random (seed=70)\nARI={ari_bad:.3f}"),
        (labels_pp_single, ari_pp_single, f"K-Means++ Single\nARI={ari_pp_single:.3f}"),
        (labels_pp_10, ari_pp_10, f"K-Means++ 10 runs\nARI={ari_pp_10:.3f}"),
    ]
    for ax, (labels, ari, title) in zip(axes, datasets):
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10', s=20, alpha=0.7,
                   edgecolors='white', linewidths=0.3)
        ax.set_title(title)
        ax.set_xlabel("Feature 0")
        ax.set_ylabel("Feature 1")
        ax.grid(alpha=0.2)
    fig.suptitle("Initialization Comparison: Random vs K-Means++", fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_dir / "lesson_9_2_init_comparison.png", dpi=140)
    plt.close(fig)

    # Plot 5: k sweep (section 9.4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(k_values, inertias, marker='o', linewidth=2, color='#1f77b4', markersize=6)
    ax1.set_xlabel("k (number of clusters)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Inertia vs k (Elbow method)")
    ax1.grid(alpha=0.3)

    ax2.plot(k_values, silhouettes, marker='s', linewidth=2, color='#ff7f0e', markersize=6)
    ax2.axvline(x=best_silhouette_k, color='#2ca02c', linestyle='--', linewidth=1.5,
                label=f'Best k={best_silhouette_k}')
    ax2.set_xlabel("k (number of clusters)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Score vs k")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "lesson_9_2_k_sweep.png", dpi=140)
    plt.close(fig)

    # Plot 6: Limitations comparison (section 9.5)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].scatter(X_ellipsoid[:, 0], X_ellipsoid[:, 1], c=y_ellipsoid, cmap='viridis',
                       s=20, alpha=0.7, edgecolors='white', linewidths=0.3)
    axes[0, 0].set_title("Ellipsoidal - Ground Truth")
    axes[0, 0].grid(alpha=0.2)

    axes[0, 1].scatter(X_ellipsoid[:, 0], X_ellipsoid[:, 1], c=labels_kmeans_ell, cmap='tab10',
                       s=20, alpha=0.7, edgecolors='white', linewidths=0.3)
    axes[0, 1].set_title(f"K-Means (ARI={ari_kmeans_ell:.3f})")
    axes[0, 1].grid(alpha=0.2)

    axes[0, 2].scatter(X_ellipsoid[:, 0], X_ellipsoid[:, 1], c=labels_gmm_ell, cmap='tab10',
                       s=20, alpha=0.7, edgecolors='white', linewidths=0.3)
    axes[0, 2].set_title(f"GMM (ARI={ari_gmm_ell:.3f})")
    axes[0, 2].grid(alpha=0.2)

    axes[1, 0].scatter(X_moons[:, 0], X_moons[:, 1], c=y_moons, cmap='viridis',
                       s=20, alpha=0.7, edgecolors='white', linewidths=0.3)
    axes[1, 0].set_title("Two Moons - Ground Truth")
    axes[1, 0].grid(alpha=0.2)

    axes[1, 1].scatter(X_moons[:, 0], X_moons[:, 1], c=labels_kmeans_moons, cmap='tab10',
                       s=20, alpha=0.7, edgecolors='white', linewidths=0.3)
    axes[1, 1].set_title(f"K-Means on Moons (ARI={ari_kmeans_moons:.3f})")
    axes[1, 1].grid(alpha=0.2)

    axes[1, 2].scatter(X_moons[:, 0], X_moons[:, 1], c=labels_dbscan_moons, cmap='tab10',
                       s=20, alpha=0.7, edgecolors='white', linewidths=0.3)
    axes[1, 2].set_title(f"DBSCAN on Moons (ARI={ari_dbscan_moons:.3f})")
    axes[1, 2].grid(alpha=0.2)

    fig.suptitle("K-Means Limitations: Non-convex and Non-spherical Clusters", fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_dir / "lesson_9_2_limitations.png", dpi=140)
    plt.close(fig)

    # CSV: metrics summary
    csv_path = out_dir / "lesson_9_2_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("section,metric,value\n")
        f.write(f"9_1,inertia,{kmeans_basic.inertia_:.4f}\n")
        f.write(f"9_1,ari_post_fit,{ari_basic:.4f}\n")
        f.write(f"9_2,scratch_inertia,{result_scratch['inertia']:.4f}\n")
        f.write(f"9_2,sklearn_inertia,{sklearn_model.inertia_:.4f}\n")
        f.write(f"9_2,inertia_abs_diff,{inertia_abs_diff:.10f}\n")
        f.write(f"9_2,ari_scratch_vs_sklearn,{ari_scratch_vs_sklearn:.4f}\n")
        f.write(f"9_3,bad_random_ari,{ari_bad:.4f}\n")
        f.write(f"9_3,kmeanspp_single_ari,{ari_pp_single:.4f}\n")
        f.write(f"9_3,kmeanspp_10runs_ari,{ari_pp_10:.4f}\n")
        f.write(f"9_3,inertia_reduction_pct,{inertia_reduction_pct:.2f}\n")
        f.write(f"9_4,best_silhouette_k,{best_silhouette_k}\n")
        f.write(f"9_4,best_silhouette_value,{silhouettes[best_k_idx]:.4f}\n")
        f.write(f"9_5,ellipsoidal_kmeans_ari,{ari_kmeans_ell:.4f}\n")
        f.write(f"9_5,ellipsoidal_gmm_ari,{ari_gmm_ell:.4f}\n")
        f.write(f"9_5,moons_kmeans_ari,{ari_kmeans_moons:.4f}\n")
        f.write(f"9_5,moons_dbscan_ari,{ari_dbscan_moons:.4f}\n")
        f.write(f"9_5,circles_kmeans_ari,{ari_kmeans_circles:.4f}\n")
        f.write(f"9_5,circles_dbscan_ari,{ari_dbscan_circles:.4f}\n")
    print(f"Saved: {csv_path}")

    print(f"\nSaved 6 plots to {out_dir}")


if __name__ == "__main__":
    main()
