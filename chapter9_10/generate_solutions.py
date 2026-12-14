"""Generate solutions and visualizations for Lesson 9.10: Other Clustering Algorithms.

Run:
    python generate_solutions.py

Outputs:
    lesson_9_10_solutions.json
    outputs/lesson_9_10_metrics.csv
    outputs/01_two_moons_ground_truth.png
    outputs/02_clustering_comparison.png
    outputs/03_ari_comparison.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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

HERE = Path(__file__).resolve().parent


def count_clusters_and_noise(labels: np.ndarray) -> tuple[int, int]:
    unique = set(labels.tolist())
    noise_count = int(np.sum(labels == -1))
    cluster_count = len(unique - {-1})
    return cluster_count, noise_count


def main() -> None:
    X, y_true = make_moons(n_samples=500, noise=0.06, random_state=42)

    print("=== DATASET ===")
    print(f"X shape: {X.shape}")
    print(f"True clusters: {len(np.unique(y_true))}")
    print(f"Samples per cluster: {np.bincount(y_true).tolist()}")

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

    models = [
        ("Agglomerative (single linkage)", agglomerative),
        ("BIRCH", birch),
        ("Mean Shift", mean_shift),
        ("Affinity Propagation", affinity),
        ("Spectral Clustering", spectral),
    ]

    print("\n=== ALGORITHM COMPARISON ===")
    print(f"{'Algorithm':<35} {'Clusters':>8} {'Noise':>7} {'ARI':>10}")
    print("-" * 65)

    results = []
    for name, model in models:
        labels = model.fit_predict(X)
        n_clusters, n_noise = count_clusters_and_noise(labels)
        ari = adjusted_rand_score(y_true, labels)
        results.append({
            "name": name,
            "labels": labels.tolist(),
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "ari": round(float(ari), 4),
        })
        print(f"{name:<35} {n_clusters:>8} {n_noise:>7} {ari:>10.4f}")

    # Assemble JSON
    points = [
        [round(float(X[i, 0]), 4), round(float(X[i, 1]), 4), int(y_true[i])]
        for i in range(len(X))
    ]

    payload = {
        "meta": {
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "true_clusters": int(len(np.unique(y_true))),
            "noise_level": 0.06,
            "random_state": 42,
            "meanshift_bandwidth": round(float(bandwidth), 4),
        },
        "points": points,
        "results": results,
    }

    out_json = HERE / "lesson_9_10_solutions.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_json} ({out_json.stat().st_size} bytes)")

    # CSV
    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "lesson_9_10_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("algorithm,n_clusters,n_noise,ari\n")
        for r in results:
            f.write(f"{r['name']},{r['n_clusters']},{r['n_noise']},{r['ari']}\n")
    print(f"Saved: {csv_path}")

    # Plot 1: Ground truth
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(X[:, 0], X[:, 1], c=y_true, cmap="viridis", s=13, edgecolors="white", linewidths=0.4)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("Two Moons Dataset - Ground Truth (500 samples)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "01_two_moons_ground_truth.png", dpi=140)
    plt.close(fig)

    # Plot 2: All algorithms comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    axes = axes.ravel()

    axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap="viridis", s=13)
    axes[0].set_title("Ground truth (evaluation only)")

    for ax, r in zip(axes[1:], results):
        ax.scatter(X[:, 0], X[:, 1], c=r["labels"], cmap="tab10", s=13)
        ax.set_title(
            f"{r['name']}\n"
            f"clusters={r['n_clusters']}, noise={r['n_noise']}, ARI={r['ari']:.3f}"
        )

    for ax in axes:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.2)

    fig.suptitle("Other Clustering Algorithms on Two Moons", fontsize=16)
    fig.savefig(out_dir / "02_clustering_comparison.png", dpi=140)
    plt.close(fig)

    # Plot 3: ARI comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [r["name"].replace("\n", " ") for r in results]
    aris = [r["ari"] for r in results]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    bars = ax.bar(names, aris, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_ylabel("Adjusted Rand Index (ARI)")
    ax.set_title("Clustering Quality Comparison - ARI Score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    for bar, ari in zip(bars, aris):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{ari:.3f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_dir / "03_ari_comparison.png", dpi=140)
    plt.close(fig)

    print(f"Saved 3 plots to {out_dir}")


if __name__ == "__main__":
    main()
