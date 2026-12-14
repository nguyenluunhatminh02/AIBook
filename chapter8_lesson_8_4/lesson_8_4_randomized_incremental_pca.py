"""Lesson 8.4 — Randomized PCA & Incremental PCA.

A runnable, bilingual companion to Chapter 8 of Hands-On Machine Learning,
3rd Edition. The experiments compare full SVD PCA, randomized PCA, and
IncrementalPCA on a deterministic synthetic dataset, then demonstrate memmap.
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
from sklearn.decomposition import PCA, IncrementalPCA

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
N_SAMPLES = 1_500
N_FEATURES = 1_000
N_LATENT = 30
N_COMPONENTS = 30
BATCH_SIZE = 300


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Create 80-feature data driven by 10 latent variables plus small noise."""
    rng = np.random.default_rng(RANDOM_STATE)
    latent = rng.normal(size=(N_SAMPLES, N_LATENT))
    loadings = rng.normal(size=(N_LATENT, N_FEATURES))
    X = latent @ loadings + 0.15 * rng.normal(size=(N_SAMPLES, N_FEATURES))
    X = X.astype(np.float64)
    return X, latent


def fit_timed(model: Any, X: np.ndarray) -> tuple[Any, float]:
    start = time.perf_counter()
    model.fit(X)
    return model, time.perf_counter() - start


def mse_reconstruction(model: Any, X: np.ndarray) -> float:
    X_reduced = model.transform(X)
    X_recovered = model.inverse_transform(X_reduced)
    return float(np.mean((X - X_recovered) ** 2))


def fit_incremental_partial(X: np.ndarray, n_components: int, batch_size: int) -> tuple[IncrementalPCA, float]:
    """Fit IPCA by feeding mini-batches through partial_fit()."""
    model = IncrementalPCA(n_components=n_components, batch_size=batch_size)
    start = time.perf_counter()
    for start_idx in range(0, len(X), batch_size):
        batch = X[start_idx:start_idx + batch_size]
        if len(batch) < n_components:
            # Merge a too-small tail with the preceding batch for safety.
            raise ValueError("Every partial_fit batch must contain at least n_components samples.")
        model.partial_fit(batch)
    return model, time.perf_counter() - start


def fit_incremental_memmap(X: np.ndarray, n_components: int, batch_size: int) -> tuple[IncrementalPCA, Path, Path, float]:
    """Write raw float32 values to memmap, then stream batches into IPCA."""
    raw_path = OUT / "synthetic_features.mmap"
    reduced_path = OUT / "synthetic_reduced.mmap"
    mm = np.memmap(raw_path, dtype="float32", mode="w+", shape=X.shape)
    mm[:] = X.astype("float32")
    mm.flush()
    del mm

    X_mm = np.memmap(raw_path, dtype="float32", mode="r", shape=X.shape)
    model = IncrementalPCA(n_components=n_components, batch_size=batch_size)
    start = time.perf_counter()
    for start_idx in range(0, len(X_mm), batch_size):
        model.partial_fit(X_mm[start_idx:start_idx + batch_size])
    elapsed = time.perf_counter() - start

    # Transform in batches too, so the reduced output need not be materialized all at once.
    reduced_shape = (X.shape[0], n_components)
    Z_mm = np.memmap(reduced_path, dtype="float32", mode="w+", shape=reduced_shape)
    for start_idx in range(0, len(X_mm), batch_size):
        Z_mm[start_idx:start_idx + batch_size] = model.transform(X_mm[start_idx:start_idx + batch_size])
    Z_mm.flush()
    del Z_mm, X_mm
    return model, raw_path, reduced_path, elapsed


def save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(models: dict[str, Any], X: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for name, model in models.items():
        cumulative = np.cumsum(model.explained_variance_ratio_)
        ax.plot(np.arange(1, len(cumulative) + 1), cumulative, marker="o", ms=3, label=name)
    ax.axhline(0.95, color="black", linestyle="--", linewidth=1, label="95% variance target")
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance ratio",
           title="Full PCA vs Randomized PCA vs Incremental PCA")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_explained_variance_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_reconstruction(X: np.ndarray, models: dict[str, Any]) -> None:
    names, values = [], []
    for name, model in models.items():
        names.append(name)
        values.append(mse_reconstruction(model, X))
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    bars = ax.bar(names, values)
    ax.set(ylabel="Reconstruction MSE", title=f"Reconstruction error with {N_COMPONENTS} components")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.4f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "02_reconstruction_mse.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_timing(rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    labels = [r["method"] for r in rows]
    times = [r["fit_seconds"] for r in rows]
    bars = ax.bar(labels, times)
    ax.set(ylabel="Fit time (seconds)", title="Observed fit time on this machine")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{value:.4f}s", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUT / "03_fit_time_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def run_main() -> dict[str, Any]:
    X, latent = make_dataset()
    print("Lesson 8.4 — Randomized PCA & Incremental PCA")
    print(f"Dataset: {X.shape[0]} samples × {X.shape[1]} features; latent factors={N_LATENT}")
    print(f"Target components={N_COMPONENTS}; incremental batch size={BATCH_SIZE}")

    full, full_time = fit_timed(PCA(n_components=N_COMPONENTS, svd_solver="full"), X)
    randomized, random_time = fit_timed(
        PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=RANDOM_STATE), X
    )
    incremental, incremental_time = fit_incremental_partial(X, N_COMPONENTS, BATCH_SIZE)

    models = {"Full PCA": full, "Randomized PCA": randomized, "Incremental PCA": incremental}
    timings = {"Full PCA": full_time, "Randomized PCA": random_time, "Incremental PCA": incremental_time}

    rows = []
    for name, model in models.items():
        rows.append({
            "method": name,
            "n_components": int(model.n_components_),
            "cumulative_explained_variance": float(np.sum(model.explained_variance_ratio_)),
            "reconstruction_mse": mse_reconstruction(model, X),
            "fit_seconds": timings[name],
        })
        print(f"{name:18s} | variance={rows[-1]['cumulative_explained_variance']:.6f} | "
              f"reconstruction MSE={rows[-1]['reconstruction_mse']:.6f} | time={timings[name]:.4f}s")

    # Compare subspaces. Principal-vector signs are arbitrary, so compare subspace angles.
    from scipy.linalg import subspace_angles
    angle_random = np.degrees(subspace_angles(full.components_.T, randomized.components_.T))
    angle_incremental = np.degrees(subspace_angles(full.components_.T, incremental.components_.T))
    print("Largest principal angle (full vs randomized):", f"{np.max(angle_random):.6f} degrees")
    print("Largest principal angle (full vs incremental):", f"{np.max(angle_incremental):.6f} degrees")

    save_csv(rows, OUT / "pca_solver_comparison.csv")
    plot_comparison(models, X)
    plot_reconstruction(X, models)
    plot_timing(rows)

    mm_model, raw_path, reduced_path, memmap_time = fit_incremental_memmap(X, N_COMPONENTS, BATCH_SIZE)
    X_small = np.memmap(raw_path, dtype="float32", mode="r", shape=X.shape)
    Z_small = np.memmap(reduced_path, dtype="float32", mode="r", shape=(X.shape[0], N_COMPONENTS))
    print(f"Memmap input: {raw_path.name} | shape={X_small.shape} | dtype={X_small.dtype}")
    print(f"Memmap reduced: {reduced_path.name} | shape={Z_small.shape} | IPCA fit time={memmap_time:.4f}s")
    del X_small, Z_small

    # Precompute a compact interactive curve (1..20 components) for this deterministic dataset.
    curves: dict[str, list[dict[str, float | int]]] = {"Full PCA": [], "Randomized PCA": [], "Incremental PCA": []}
    interactive_k = [5, 10, 15, 20, 25, 30]
    for k in interactive_k:
        full_k = PCA(n_components=k, svd_solver="full").fit(X)
        rand_k = PCA(n_components=k, svd_solver="randomized", random_state=RANDOM_STATE).fit(X)
        inc_k = IncrementalPCA(n_components=k, batch_size=BATCH_SIZE)
        for start_idx in range(0, len(X), BATCH_SIZE):
            inc_k.partial_fit(X[start_idx:start_idx + BATCH_SIZE])
        for name, model in [("Full PCA", full_k), ("Randomized PCA", rand_k), ("Incremental PCA", inc_k)]:
            curves[name].append({
                "k": k,
                "variance": float(np.sum(model.explained_variance_ratio_)),
                "mse": mse_reconstruction(model, X),
            })

    payload = {
        "dataset": {"n_samples": X.shape[0], "n_features": X.shape[1], "n_latent": N_LATENT},
        "n_components": N_COMPONENTS,
        "batch_size": BATCH_SIZE,
        "summary": rows,
        "subspace_angles_degrees": {
            "randomized": angle_random.tolist(),
            "incremental": angle_incremental.tolist(),
        },
        "curves": curves,
        "notes": {
            "html_precomputed": True,
            "timings_machine_specific": True,
            "randomized_is_approximation": True,
            "ipca_uses_partial_fit": True,
        },
    }
    (HERE / "lesson_8_4_solutions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved CSV, JSON, figures, and memmap demonstration outputs in:", OUT)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist", action="store_true", help="Optionally run the book-aligned MNIST 784→154 demo (downloads OpenML data).")
    args = parser.parse_args()
    run_main()
    if args.mnist:
        run_mnist_demo()


def run_mnist_demo() -> None:
    from sklearn.datasets import fetch_openml
    print("\nFetching MNIST from OpenML (requires Internet)...")
    mnist = fetch_openml("mnist_784", as_frame=False)
    X_train = mnist.data[:60_000].astype(np.float32)
    print("MNIST training shape:", X_train.shape)
    print("Book example: PCA(n_components=154, svd_solver='randomized')")
    model = PCA(n_components=154, svd_solver="randomized", random_state=RANDOM_STATE)
    start = time.perf_counter()
    X_reduced = model.fit_transform(X_train)
    elapsed = time.perf_counter() - start
    print("Reduced shape:", X_reduced.shape)
    print("Explained variance:", float(model.explained_variance_ratio_.sum()))
    print("Fit + transform seconds:", f"{elapsed:.2f}")
    # Save only a small reconstruction sample to avoid creating a large extra file.
    X_recovered = model.inverse_transform(X_reduced[:12])
    fig, axes = plt.subplots(2, 12, figsize=(14, 2.8))
    for i in range(12):
        axes[0, i].imshow(X_train[i].reshape(28, 28), cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(X_recovered[i].reshape(28, 28), cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=8)
    axes[1, 0].set_ylabel("Recovered", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "04_mnist_reconstruction_optional.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
