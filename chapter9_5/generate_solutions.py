"""Generate solution data for Lesson 9.5: K-Means Limitations.

Outputs:
- lesson_9_5_solutions.json: all data for the interactive HTML lesson
- outputs/01_ellipsoidal_comparison.png
- outputs/02_two_moons_comparison.png
- outputs/03_concentric_circles_comparison.png
- outputs/04_ari_comparison.png
- outputs/lesson_9_5_metrics.csv

The generated ground-truth labels are used only for post-training evaluation
(Adjusted Rand Index); they are never passed to K-Means, GMM, or DBSCAN.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_circles, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
RANDOM_STATE = 42


def make_ellipsoidal_blobs(random_state: int = RANDOM_STATE):
    """Three clusters with different elliptical shapes and densities."""
    rng = np.random.default_rng(random_state)
    means = [(-4.0, 0.0), (0.0, 0.0), (4.0, 0.5)]
    covariances = [
        np.array([[1.25, 0.72], [0.72, 0.65]]),
        np.array([[0.32, -0.12], [-0.12, 1.75]]),
        np.array([[1.05, -0.42], [-0.42, 0.30]]),
    ]
    sizes = [260, 220, 180]
    parts = [
        rng.multivariate_normal(mean, cov, size=n)
        for mean, cov, n in zip(means, covariances, sizes)
    ]
    X = np.vstack(parts)
    y = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])
    return X, y


def cluster_counts(labels: np.ndarray) -> tuple[int, int]:
    unique = set(labels.tolist())
    noise = int(np.sum(labels == -1))
    return len(unique - {-1}), noise


def plot_panel(ax, X, labels, title):
    ax.scatter(X[:, 0], X[:, 1], c=labels, s=12, cmap="tab10", alpha=0.8,
               linewidths=0)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main() -> None:
    lines: list[str] = []

    # ── Dataset A: ellipsoidal clusters, K-Means vs GMM ──
    X_ell, y_ell = make_ellipsoidal_blobs()
    km_ell = KMeans(n_clusters=3, n_init=20, random_state=RANDOM_STATE)
    gmm_ell = GaussianMixture(n_components=3, covariance_type="full",
                              n_init=5, random_state=RANDOM_STATE)
    labels_km_ell = km_ell.fit_predict(X_ell)
    labels_gmm_ell = gmm_ell.fit_predict(X_ell)
    ari_km_ell = float(adjusted_rand_score(y_ell, labels_km_ell))
    ari_gmm_ell = float(adjusted_rand_score(y_ell, labels_gmm_ell))

    lines.append("=== Dataset A: Ellipsoidal clusters ===")
    lines.append(f"X shape: {X_ell.shape}; clusters: 3")
    lines.append(f"K-Means | inertia={km_ell.inertia_:.2f} | ARI={ari_km_ell:.4f}")
    lines.append(f"GMM full covariance | lower bound={gmm_ell.lower_bound_:.4f} | ARI={ari_gmm_ell:.4f}")

    # ── Dataset B: two moons, K-Means vs DBSCAN ──
    X_moon, y_moon = make_moons(n_samples=600, noise=0.06,
                                random_state=RANDOM_STATE)
    km_moon = KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE)
    db_moon = DBSCAN(eps=0.18, min_samples=5)
    labels_km_moon = km_moon.fit_predict(X_moon)
    labels_db_moon = db_moon.fit_predict(X_moon)
    ari_km_moon = float(adjusted_rand_score(y_moon, labels_km_moon))
    ari_db_moon = float(adjusted_rand_score(y_moon, labels_db_moon))
    n_cl_db_moon, n_noise_db_moon = cluster_counts(labels_db_moon)

    lines.append("=== Dataset B: Two moons ===")
    lines.append(f"X shape: {X_moon.shape}; clusters: 2")
    lines.append(f"K-Means | inertia={km_moon.inertia_:.2f} | ARI={ari_km_moon:.4f}")
    lines.append(f"DBSCAN | clusters={n_cl_db_moon} | noise={n_noise_db_moon} | ARI={ari_db_moon:.4f}")

    # ── Dataset C: concentric circles, K-Means vs DBSCAN ──
    X_circle, y_circle = make_circles(n_samples=600, factor=0.42, noise=0.045,
                                      random_state=RANDOM_STATE)
    km_circle = KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE)
    db_circle = DBSCAN(eps=0.12, min_samples=5)
    labels_km_circle = km_circle.fit_predict(X_circle)
    labels_db_circle = db_circle.fit_predict(X_circle)
    ari_km_circle = float(adjusted_rand_score(y_circle, labels_km_circle))
    ari_db_circle = float(adjusted_rand_score(y_circle, labels_db_circle))
    n_cl_db_circle, n_noise_db_circle = cluster_counts(labels_db_circle)

    lines.append("=== Dataset C: Concentric circles ===")
    lines.append(f"X shape: {X_circle.shape}; clusters: 2")
    lines.append(f"K-Means | inertia={km_circle.inertia_:.2f} | ARI={ari_km_circle:.4f}")
    lines.append(f"DBSCAN | clusters={n_cl_db_circle} | noise={n_noise_db_circle} | ARI={ari_db_circle:.4f}")
    lines.append("Note: ARI is computed after fitting only; y_true is never passed to the models.")

    # ── Figures ──
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    plot_panel(axes[0], X_ell, y_ell, "Ellipsoids: generated groups")
    plot_panel(axes[1], X_ell, labels_km_ell, f"K-Means | ARI={ari_km_ell:.4f}")
    plot_panel(axes[2], X_ell, labels_gmm_ell, f"GMM full cov | ARI={ari_gmm_ell:.4f}")
    fig.suptitle("Ellipsoidal clusters: K-Means vs Gaussian Mixture", fontsize=13)
    fig.savefig(out / "01_ellipsoidal_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    plot_panel(axes[0], X_moon, y_moon, "Two moons: generated groups")
    plot_panel(axes[1], X_moon, labels_km_moon, f"K-Means | ARI={ari_km_moon:.4f}")
    plot_panel(axes[2], X_moon, labels_db_moon,
               f"DBSCAN eps=0.18 | ARI={ari_db_moon:.4f}")
    fig.suptitle("Two moons: K-Means vs DBSCAN", fontsize=13)
    fig.savefig(out / "02_two_moons_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    plot_panel(axes[0], X_circle, y_circle, "Circles: generated groups")
    plot_panel(axes[1], X_circle, labels_km_circle, f"K-Means | ARI={ari_km_circle:.4f}")
    plot_panel(axes[2], X_circle, labels_db_circle,
               f"DBSCAN eps=0.12 | ARI={ari_db_circle:.4f}")
    fig.suptitle("Concentric circles: K-Means vs DBSCAN", fontsize=13)
    fig.savefig(out / "03_concentric_circles_comparison.png", dpi=160)
    plt.close(fig)

    # ARI comparison bar chart
    groups = ["Ellipsoids", "Two moons", "Circles"]
    km_aris = [ari_km_ell, ari_km_moon, ari_km_circle]
    alt_aris = [ari_gmm_ell, ari_db_moon, ari_db_circle]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    b1 = ax.bar(x - 0.18, km_aris, 0.36, label="K-Means", color="#1f77b4")
    b2 = ax.bar(x + 0.18, alt_aris, 0.36, label="GMM / DBSCAN", color="#ff7f0e")
    ax.bar_label(b1, fmt="%.3f", fontsize=9, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=9, padding=2)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Adjusted Rand Index (vs hidden ground truth)")
    ax.set_title("K-Means ARI vs alternative algorithm ARI")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(out / "04_ari_comparison.png", dpi=160)
    plt.close(fig)

    # ── CSV ──
    csv_path = out / "lesson_9_5_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("dataset,n_samples,n_true_clusters,algorithm,params,"
                "inertia,lower_bound,n_clusters_found,n_noise,ari\n")
        f.write(f"ellipsoidal,{len(X_ell)},3,K-Means,k=3 n_init=20,"
                f"{km_ell.inertia_:.6f},,,,{ari_km_ell:.6f}\n")
        f.write(f"ellipsoidal,{len(X_ell)},3,GMM,covariance_type=full n_init=5,"
                f",{gmm_ell.lower_bound_:.6f},,,{ari_gmm_ell:.6f}\n")
        f.write(f"two_moons,{len(X_moon)},2,K-Means,k=2 n_init=20,"
                f"{km_moon.inertia_:.6f},,,,{ari_km_moon:.6f}\n")
        f.write(f"two_moons,{len(X_moon)},2,DBSCAN,eps=0.18 min_samples=5,"
                f",,{n_cl_db_moon},{n_noise_db_moon},{ari_db_moon:.6f}\n")
        f.write(f"circles,{len(X_circle)},2,K-Means,k=2 n_init=20,"
                f"{km_circle.inertia_:.6f},,,,{ari_km_circle:.6f}\n")
        f.write(f"circles,{len(X_circle)},2,DBSCAN,eps=0.12 min_samples=5,"
                f",,{n_cl_db_circle},{n_noise_db_circle},{ari_db_circle:.6f}\n")

    # ── JSON ──
    solutions = {
        "meta": {
            "random_state": RANDOM_STATE,
            "note": ("Ground-truth labels are used only for post-fit ARI "
                     "evaluation; never passed to the models."),
        },
        "datasets": {
            "ellipsoidal": {
                "label": "Ellipsoidal blobs",
                "n_samples": int(len(X_ell)),
                "n_true_clusters": 3,
                "X": np.round(X_ell, 4).tolist(),
                "y_true": y_ell.astype(int).tolist(),
                "kmeans": {
                    "params": "k=3, n_init=20",
                    "inertia": float(km_ell.inertia_),
                    "ari": ari_km_ell,
                    "labels": labels_km_ell.astype(int).tolist(),
                },
                "alternative": {
                    "name": "GMM (full covariance)",
                    "params": "n_components=3, covariance_type=full, n_init=5",
                    "lower_bound": float(gmm_ell.lower_bound_),
                    "ari": ari_gmm_ell,
                    "labels": labels_gmm_ell.astype(int).tolist(),
                },
            },
            "moons": {
                "label": "Two moons",
                "n_samples": int(len(X_moon)),
                "n_true_clusters": 2,
                "X": np.round(X_moon, 4).tolist(),
                "y_true": y_moon.astype(int).tolist(),
                "kmeans": {
                    "params": "k=2, n_init=20",
                    "inertia": float(km_moon.inertia_),
                    "ari": ari_km_moon,
                    "labels": labels_km_moon.astype(int).tolist(),
                },
                "alternative": {
                    "name": "DBSCAN",
                    "params": "eps=0.18, min_samples=5",
                    "n_clusters": n_cl_db_moon,
                    "n_noise": n_noise_db_moon,
                    "ari": ari_db_moon,
                    "labels": labels_db_moon.astype(int).tolist(),
                },
            },
            "circles": {
                "label": "Concentric circles",
                "n_samples": int(len(X_circle)),
                "n_true_clusters": 2,
                "X": np.round(X_circle, 4).tolist(),
                "y_true": y_circle.astype(int).tolist(),
                "kmeans": {
                    "params": "k=2, n_init=20",
                    "inertia": float(km_circle.inertia_),
                    "ari": ari_km_circle,
                    "labels": labels_km_circle.astype(int).tolist(),
                },
                "alternative": {
                    "name": "DBSCAN",
                    "params": "eps=0.12, min_samples=5",
                    "n_clusters": n_cl_db_circle,
                    "n_noise": n_noise_db_circle,
                    "ari": ari_db_circle,
                    "labels": labels_db_circle.astype(int).tolist(),
                },
            },
        },
        "ari_table": [
            {"dataset": "Ellipsoidal blobs", "kmeans": ari_km_ell,
             "alternative": ari_gmm_ell, "alt_name": "GMM"},
            {"dataset": "Two moons", "kmeans": ari_km_moon,
             "alternative": ari_db_moon, "alt_name": "DBSCAN"},
            {"dataset": "Concentric circles", "kmeans": ari_km_circle,
             "alternative": ari_db_circle, "alt_name": "DBSCAN"},
        ],
        "terminal_output": "\n".join(lines),
    }

    json_path = HERE / "lesson_9_5_solutions.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(solutions, f, indent=2, ensure_ascii=False)

    print(lines[0])
    print(lines[1])
    print(lines[2])
    print(lines[3])
    print()
    print(lines[4])
    print(lines[5])
    print(lines[6])
    print(lines[7])
    print()
    print(lines[8])
    print(lines[9])
    print(lines[10])
    print(lines[11])
    print()
    print(lines[12])
    print()
    print(f"Saved: {json_path.name} ({json_path.stat().st_size} bytes)")
    print(f"Saved 4 plots + 1 CSV to {out}")


if __name__ == "__main__":
    main()
