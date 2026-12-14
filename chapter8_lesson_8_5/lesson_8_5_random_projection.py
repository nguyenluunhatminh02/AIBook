"""Lesson 8.5 — Random Projection & Johnson–Lindenstrauss Lemma.

Book-aligned topics from Hands-On Machine Learning, 3rd Edition, Chapter 8:
- Johnson–Lindenstrauss distance-preservation bound
- Gaussian random projection
- Sparse random projection and its density
- Distance-distortion diagnostics

The script uses a deterministic synthetic dataset so it runs offline.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.random_projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
    johnson_lindenstrauss_min_dim,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
N_SAMPLES = 500
N_FEATURES = 1000
EPSILON = 0.5
D_MIN = int(johnson_lindenstrauss_min_dim(n_samples=N_SAMPLES, eps=EPSILON))
DIMENSIONS = [50, 100, 150, 200, D_MIN, 400]


def make_dataset() -> np.ndarray:
    """Create an offline high-dimensional dataset with reproducible samples."""
    rng = np.random.default_rng(RANDOM_STATE)
    # A dense, isotropic dataset is useful for testing pairwise distances.
    return rng.normal(size=(N_SAMPLES, N_FEATURES)).astype(np.float64)


def summarize_squared_distance_distortion(X: np.ndarray, Z: np.ndarray) -> dict[str, float]:
    """Summarize relative distortion of pairwise squared Euclidean distances.

    JL's guarantee is stated for squared distances:
      (1-eps)||x_i-x_j||^2 <= ||R x_i-R x_j||^2 <= (1+eps)||x_i-x_j||^2
    """
    original_sq = pdist(X, metric="sqeuclidean")
    reduced_sq = pdist(Z, metric="sqeuclidean")
    ratios = reduced_sq / np.maximum(original_sq, np.finfo(float).tiny)
    relative_error = ratios - 1.0
    abs_error = np.abs(relative_error)
    return {
        "mean_abs_squared_distance_error": float(abs_error.mean()),
        "median_abs_squared_distance_error": float(np.median(abs_error)),
        "p95_abs_squared_distance_error": float(np.quantile(abs_error, 0.95)),
        "max_abs_squared_distance_error": float(abs_error.max()),
        "fraction_pairs_within_epsilon": float(np.mean(abs_error <= EPSILON)),
        "squared_distance_ratio_min": float(ratios.min()),
        "squared_distance_ratio_max": float(ratios.max()),
    }


def projection_matrix_stats(model: Any, n_features: int) -> dict[str, float | int | None]:
    components = model.components_
    if hasattr(components, "nnz"):
        total = int(components.shape[0] * components.shape[1])
        nnz = int(components.nnz)
        density = nnz / total
        sparse_bytes = int(components.data.nbytes + components.indices.nbytes + components.indptr.nbytes)
        dense_bytes = int(total * components.dtype.itemsize)
        return {
            "matrix_density": float(density),
            "matrix_nonzero_count": nnz,
            "matrix_storage_bytes": sparse_bytes,
            "dense_equivalent_bytes": dense_bytes,
            "storage_ratio_vs_dense": float(sparse_bytes / dense_bytes),
        }
    dense = np.asarray(components)
    total = dense.size
    return {
        "matrix_density": float(np.count_nonzero(dense) / total),
        "matrix_nonzero_count": int(np.count_nonzero(dense)),
        "matrix_storage_bytes": int(dense.nbytes),
        "dense_equivalent_bytes": int(dense.nbytes),
        "storage_ratio_vs_dense": 1.0,
    }


def run_experiments() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    X = make_dataset()
    rows: list[dict[str, Any]] = []
    all_payload: dict[str, Any] = {
        "experiment": {
            "n_samples": N_SAMPLES,
            "n_features": N_FEATURES,
            "epsilon": EPSILON,
            "theoretical_min_dimensions": D_MIN,
            "dimensions_tested": DIMENSIONS,
            "note": "Metrics are empirical squared-distance distortions on a fixed synthetic dataset. JL is a high-probability bound, not a promise that every finite run has zero violations.",
        },
        "results": [],
    }

    for d in DIMENSIONS:
        for method_name, estimator_cls in [
            ("GaussianRandomProjection", GaussianRandomProjection),
            ("SparseRandomProjection", SparseRandomProjection),
        ]:
            model = estimator_cls(n_components=d, random_state=RANDOM_STATE)
            start = time.perf_counter()
            Z = model.fit_transform(X)
            fit_transform_seconds = time.perf_counter() - start
            distortion = summarize_squared_distance_distortion(X, Z)
            matrix_stats = projection_matrix_stats(model, N_FEATURES)
            row: dict[str, Any] = {
                "method": method_name,
                "n_samples": N_SAMPLES,
                "n_features_original": N_FEATURES,
                "n_components": d,
                "epsilon_reference": EPSILON,
                "fit_transform_seconds": fit_transform_seconds,
                "output_shape": str(tuple(Z.shape)),
                **distortion,
                **matrix_stats,
            }
            rows.append(row)
            all_payload["results"].append(row)

    return rows, all_payload


def save_outputs(rows: list[dict[str, Any]], payload: dict[str, Any]) -> None:
    csv_path = OUT / "random_projection_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (HERE / "lesson_8_5_solutions.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def plot_distortion(rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for method in ("GaussianRandomProjection", "SparseRandomProjection"):
        selected = [r for r in rows if r["method"] == method]
        selected.sort(key=lambda r: r["n_components"])
        ax.plot(
            [r["n_components"] for r in selected],
            [r["p95_abs_squared_distance_error"] for r in selected],
            marker="o", linewidth=2, label=method,
        )
    ax.axvline(D_MIN, linestyle="--", linewidth=1.4, label=f"JL bound for ε={EPSILON}: d={D_MIN}")
    ax.set(title="95th percentile of absolute squared-distance distortion",
           xlabel="Projected dimensions (d)", ylabel="95th percentile |distance ratio − 1|")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_squared_distance_distortion.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_storage(rows: list[dict[str, Any]]) -> None:
    selected = [r for r in rows if r["n_components"] == D_MIN]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels = [r["method"].replace("RandomProjection", " RP") for r in selected]
    values = [r["matrix_storage_bytes"] / (1024**2) for r in selected]
    ax.bar(labels, values)
    ax.set(title=f"Projection matrix storage at d={D_MIN}", ylabel="Storage (MiB)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "02_projection_matrix_storage.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("Lesson 8.5 — Random Projection & Johnson–Lindenstrauss")
    print(f"Dataset shape: ({N_SAMPLES}, {N_FEATURES})")
    print(f"Reference epsilon: {EPSILON}")
    print(f"Theoretical minimum dimensions from sklearn: {D_MIN}")
    print("\nMethod                    d    p95 |sq-distance error|    pair fraction within eps    matrix density")
    for r in rows:
        print(f"{r['method']:<26} {r['n_components']:<4} "
              f"{r['p95_abs_squared_distance_error']:<25.4f} "
              f"{r['fraction_pairs_within_epsilon']:<26.3f} "
              f"{r['matrix_density']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mnist", action="store_true", help="Reserved extension flag; this lesson's core experiment is offline and synthetic.")
    args = parser.parse_args()
    if args.mnist:
        print("This lesson's Random Projection experiments do not require MNIST; running the deterministic offline dataset instead.")
    rows, payload = run_experiments()
    save_outputs(rows, payload)
    plot_distortion(rows)
    plot_storage(rows)
    print_summary(rows)
    print(f"\nSaved outputs in: {OUT}")


if __name__ == "__main__":
    main()
