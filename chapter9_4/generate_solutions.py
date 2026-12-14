"""Generate solutions and visualizations for Lesson 9.4: Choosing K — Inertia, Elbow, Silhouette.

Run:
    python generate_solutions.py

Outputs:
    lesson_9_4_solutions.json
    outputs/lesson_9_4_metrics.csv
    outputs/01_inertia_elbow_silhouette.png
    outputs/02_silhouette_diagrams.png
    outputs/03_silhouette_vs_inertia.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score, silhouette_samples

HERE = Path(__file__).resolve().parent


def main() -> None:
    X, y_true = make_blobs(
        n_samples=600,
        centers=5,
        cluster_std=[1.0, 1.0, 1.0, 1.0, 1.0],
        random_state=42,
    )

    print("=== DATASET ===")
    print(f"X shape: {X.shape}")
    print(f"True centers: {5}")
    print(f"Samples per cluster: {np.bincount(y_true).tolist()}")
    print("Training uses X only; true labels are NOT passed to K-Means.")

    k_values = list(range(2, 11))
    sweep = []
    fitted_models: dict[int, KMeans] = {}

    for k in k_values:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = model.fit_predict(X)
        inertias = float(model.inertia_)
        sil = float(silhouette_score(X, labels))
        sweep.append({
            "k": k,
            "inertia": round(inertias, 4),
            "silhouette": round(sil, 4),
        })
        fitted_models[k] = model

    best_silhouette_k = max(sweep, key=lambda x: x["silhouette"])["k"]

    print("\n=== SWEEP k=2..10 ===")
    print(f"{'k':>3} | {'Inertia':>12} | {'Silhouette':>11}")
    print("-" * 34)
    for s in sweep:
        marker = " <-- best" if s["k"] == best_silhouette_k else ""
        print(f"{s['k']:>3} | {s['inertia']:>12.3f} | {s['silhouette']:>11.4f}{marker}")

    # Silhouette samples for candidate k
    silhouette_candidates = [3, 4, 5, 6]
    sil_samples_data = {}
    for k in silhouette_candidates:
        labels = fitted_models[k].labels_
        sample_scores = silhouette_samples(X, labels)
        sil_samples_data[str(k)] = {
            "labels": labels.tolist(),
            "scores": sample_scores.tolist(),
            "mean": round(float(silhouette_score(X, labels)), 4),
        }

    # Per-cluster silhouette means for candidate k
    sil_cluster_means = {}
    for k in silhouette_candidates:
        labels = fitted_models[k].labels_
        sample_scores = silhouette_samples(X, labels)
        means = {}
        for cid in range(k):
            cluster_mask = labels == cid
            means[str(cid)] = round(float(sample_scores[cluster_mask].mean()), 4)
        sil_cluster_means[str(k)] = means

    # Cluster sizes for each k
    cluster_sizes = {}
    for k in k_values:
        labels = fitted_models[k].labels_
        cluster_sizes[str(k)] = np.bincount(labels, minlength=k).tolist()

    # Build JSON
    points = [
        [round(float(X[i, 0]), 4), round(float(X[i, 1]), 4), int(y_true[i])]
        for i in range(len(X))
    ]

    payload = {
        "meta": {
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "true_centers": 5,
            "cluster_std": 1.0,
            "random_state": 42,
            "k_range": k_values,
            "best_silhouette_k": best_silhouette_k,
            "best_silhouette": round(float(silhouette_score(X, fitted_models[best_silhouette_k].labels_)), 4),
        },
        "points": points,
        "sweep": sweep,
        "silhouette_samples": sil_samples_data,
        "silhouette_cluster_means": sil_cluster_means,
        "cluster_sizes": cluster_sizes,
        "labels_by_k": {
            str(k): fitted_models[k].labels_.tolist()
            for k in k_values
        },
        "centroids_by_k": {
            str(k): [[round(float(c[0]), 4), round(float(c[1]), 4)]
                     for c in fitted_models[k].cluster_centers_]
            for k in k_values
        },
    }

    out_json = HERE / "lesson_9_4_solutions.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_json} ({out_json.stat().st_size} bytes)")

    # CSV
    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "lesson_9_4_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("k,inertia,silhouette\n")
        for s in sweep:
            f.write(f"{s['k']},{s['inertia']},{s['silhouette']}\n")
    print(f"Saved: {csv_path}")

    # Plot 1: Inertia elbow + Silhouette curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    axes[0].plot(k_values, [s["inertia"] for s in sweep], marker="o", color="#1f77b4")
    axes[0].set_title("Inertia vs. k (Elbow method)")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (lower is better)")
    axes[0].set_xticks(k_values)
    axes[0].grid(alpha=0.25)

    axes[1].plot(k_values, [s["silhouette"] for s in sweep], marker="o", color="#ff7f0e")
    axes[1].axvline(best_silhouette_k, linestyle="--", color="#d62728",
                     label=f"Best: k={best_silhouette_k}")
    axes[1].set_title("Mean Silhouette vs. k")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Mean silhouette (higher is better)")
    axes[1].set_xticks(k_values)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.suptitle("Lesson 9.4 — Choosing K: Inertia, Elbow, Silhouette", fontsize=13)
    fig.savefig(out_dir / "01_inertia_elbow_silhouette.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: outputs/01_inertia_elbow_silhouette.png")

    # Plot 2: Silhouette diagrams for candidate k
    fig, axes = plt.subplots(1, len(silhouette_candidates), figsize=(16, 5), sharey=True, constrained_layout=True)
    for ax, k in zip(axes, silhouette_candidates):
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
        mean_score = silhouette_score(X, labels)
        ax.axvline(mean_score, linestyle="--", linewidth=1, color="#d62728")
        ax.set_title(f"k={k}\nmean={mean_score:.3f}")
        ax.set_xlabel("Silhouette coefficient")
        ax.set_xlim(-0.2, 1.0)
        ax.set_xticks([0, 0.5, 1.0])
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_ylabel("Samples grouped by cluster")
    fig.suptitle("Silhouette diagrams for candidate k values", fontsize=13, y=1.02)
    fig.savefig(out_dir / "02_silhouette_diagrams.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: outputs/02_silhouette_diagrams.png")

    # Plot 3: Inertia vs Silhouette scatter
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    scatter = ax.scatter(
        [s["inertia"] for s in sweep],
        [s["silhouette"] for s in sweep],
        c=k_values,
        cmap="viridis",
        s=120,
        edgecolors="white",
        linewidths=1.2,
    )
    for s in sweep:
        ax.annotate(
            f"k={s['k']}",
            (s["inertia"], s["silhouette"]),
            textcoords="offset points",
            xytext=(8, 8),
            fontsize=9,
        )
    ax.set_xlabel("Inertia (lower is better)")
    ax.set_ylabel("Mean Silhouette (higher is better)")
    ax.set_title("Inertia vs. Silhouette for k=2..10")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(scatter, ax=ax, label="k")
    fig.savefig(out_dir / "03_silhouette_vs_inertia.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: outputs/03_silhouette_vs_inertia.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
