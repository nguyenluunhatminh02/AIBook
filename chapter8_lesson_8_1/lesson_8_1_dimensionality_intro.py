"""Lesson 8.1 — The Curse of Dimensionality & Projection vs. Manifold Learning.

Run: python lesson_8_1_dimensionality_intro.py

The experiments are intentionally small and deterministic. They illustrate:
- pairwise distance in random unit hypercubes as dimension grows;
- probability of being close to any boundary;
- nearest-neighbor distance with a fixed number of samples;
- why simply projecting a Swiss roll can squash layers together.

The ideal (t, y) unrolling view uses the generator's latent parameter t. It is a
geometric illustration, NOT the output of a learned algorithm such as LLE.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.datasets import make_swiss_roll

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42
EPS = 0.001
DIMS = [2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
KNN_DIMS = [2, 3, 5, 10, 20, 50, 100]
N_PAIRS = 50_000
N_SAMPLES = 1_200


def probability_near_any_boundary(d: int, eps: float = EPS) -> float:
    """P(min distance to any face of [0,1]^d < eps), for uniform points."""
    if not 0 <= eps <= 0.5:
        raise ValueError("eps must be between 0 and 0.5")
    return float(-np.expm1(d * np.log1p(-2 * eps)))


def main():
    rng = np.random.default_rng(SEED)
    pair_means, pair_stds = [], []
    print("Lesson 8.1 — Curse of Dimensionality")
    print("Pairwise distances in random unit hypercubes")
    print(f"{'Dimensions':>12} {'Mean distance':>16} {'Boundary prob.':>18}")
    for d in DIMS:
        a, b = rng.random((N_PAIRS, d)), rng.random((N_PAIRS, d))
        dist = np.linalg.norm(a - b, axis=1)
        pair_means.append(float(dist.mean()))
        pair_stds.append(float(dist.std()))
        print(f"{d:>12} {dist.mean():>16.4f} {probability_near_any_boundary(d):>17.2%}")

    nn_means, nn_medians = [], []
    print("\nNearest-neighbor distance with a fixed number of samples")
    for d in KNN_DIMS:
        X = rng.random((N_SAMPLES, d))
        D = cdist(X, X)
        np.fill_diagonal(D, np.inf)
        nearest = D.min(axis=1)
        nn_means.append(float(nearest.mean()))
        nn_medians.append(float(np.median(nearest)))
        print(f"d={d:>3}: mean NN={nearest.mean():.4f}, median NN={np.median(nearest):.4f}")

    # Save one CSV with Monte Carlo observations.
    with (OUT / "curse_of_dimensionality_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dimensions", "mean_pairwise_distance_mc", "std_pairwise_distance_mc", "prob_within_0_001_of_any_boundary", "n_samples_for_knn", "mean_nearest_neighbor_distance", "median_nearest_neighbor_distance"])
        for i, d in enumerate(DIMS):
            if d in KNN_DIMS:
                j = KNN_DIMS.index(d)
                writer.writerow([d, pair_means[i], pair_stds[i], probability_near_any_boundary(d), N_SAMPLES, nn_means[j], nn_medians[j]])
            else:
                writer.writerow([d, pair_means[i], pair_stds[i], probability_near_any_boundary(d), "", "", ""])

    # Generate the Swiss roll visualization.
    X, t = make_swiss_roll(n_samples=1000, noise=0.15, random_state=SEED)
    projected = X[:, [0, 1]]  # drop x3; different turns may overlap
    ideal_unrolled = np.column_stack([t, X[:, 1]])
    fig = plt.figure(figsize=(15, 4.8))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=8, alpha=0.8)
    ax1.set(title="Original 3D Swiss roll", xlabel="x1", ylabel="x2", zlabel="x3")
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.scatter(projected[:, 0], projected[:, 1], c=t, cmap="viridis", s=8, alpha=0.8)
    ax2.set(title="Simple projection: drop x3", xlabel="x1", ylabel="x2")
    ax2.grid(alpha=0.15)
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.scatter(ideal_unrolled[:, 0], ideal_unrolled[:, 1], c=t, cmap="viridis", s=8, alpha=0.8)
    ax3.set(title="Ideal unrolling coordinates (t, y)", xlabel="manifold coordinate t", ylabel="y")
    ax3.grid(alpha=0.15)
    fig.suptitle("Projection may squash layers; manifold-aware unrolling preserves local structure", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "04_swiss_roll_projection_vs_unrolling.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Plot pairwise distance and boundary probability.
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(DIMS, pair_means, marker="o")
    ax.set_xscale("log")
    ax.set(title="Mean pairwise distance increases with dimensionality", xlabel="Dimensions (log scale)", ylabel="Euclidean distance")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "01_pairwise_distance_vs_dimensions.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    probs = [probability_near_any_boundary(d) for d in DIMS]
    ax.plot(DIMS, np.array(probs) * 100, marker="o")
    ax.set_xscale("log")
    ax.set_ylim(-2, 102)
    ax.set(title="Probability of being within 0.001 of any hypercube face", xlabel="Dimensions (log scale)", ylabel="Probability (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "02_boundary_probability.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(KNN_DIMS, nn_means, marker="o", label="Mean nearest-neighbor distance")
    ax.plot(KNN_DIMS, nn_medians, marker="s", label="Median nearest-neighbor distance")
    ax.set_xscale("log")
    ax.set(title=f"Nearest neighbors get farther away (fixed n={N_SAMPLES})", xlabel="Dimensions (log scale)", ylabel="Euclidean distance")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "03_nearest_neighbor_distance.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved CSV and figures under: {OUT}")


if __name__ == "__main__":
    main()
