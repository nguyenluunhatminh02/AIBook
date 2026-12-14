"""Lesson 8.3 — Choosing the Number of Dimensions & PCA for Compression.

Offline experiments use sklearn's built-in 8x8 digits dataset. The optional
--mnist mode reproduces the book's MNIST/95%-variance example by downloading
MNIST from OpenML. All PCA fits in the offline evaluation are performed on
training data only; the test set is only transformed/reconstructed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def load_offline_data():
    digits = load_digits()
    X = digits.data.astype(np.float64)
    y = digits.target.astype(int)
    images = digits.images.astype(np.float64)
    X_train, X_test, y_train, y_test, img_train, img_test = train_test_split(
        X, y, images, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    return X, y, images, X_train, X_test, y_train, y_test, img_train, img_test


def choose_dimensions(cumulative: np.ndarray, thresholds=(0.80, 0.90, 0.95, 0.99)):
    rows = []
    for threshold in thresholds:
        # +1 because argmax returns a zero-based component index.
        d = int(np.argmax(cumulative >= threshold) + 1)
        rows.append({
            "target_variance": float(threshold),
            "n_components": d,
            "actual_cumulative_variance": float(cumulative[d - 1]),
        })
    return rows


def reconstruction_metrics(X_original, X_reconstructed, d, cumulative):
    return {
        "n_components": int(d),
        "retained_variance_ratio": float(cumulative[d - 1]),
        "feature_ratio": float(d / X_original.shape[1]),
        "features_removed_pct": float((1 - d / X_original.shape[1]) * 100),
        "reconstruction_mse": float(np.mean((X_original - X_reconstructed) ** 2)),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_offline_experiment():
    (X, y, images, X_train, X_test, y_train, y_test,
     img_train, img_test) = load_offline_data()

    # Fit PCA on training data only, then use cumulative explained variance.
    pca_full = PCA(svd_solver="full")
    pca_full.fit(X_train)
    ratios = pca_full.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    dimension_rows = choose_dimensions(cumulative)
    d95 = int(np.argmax(cumulative >= 0.95) + 1)

    # Book-aligned API: a float selects enough components to retain that fraction.
    pca_95 = PCA(n_components=0.95, svd_solver="full")
    X_train_reduced = pca_95.fit_transform(X_train)
    X_test_reduced = pca_95.transform(X_test)
    X_test_recovered = pca_95.inverse_transform(X_test_reduced)
    test_mse_95 = float(np.mean((X_test - X_test_recovered) ** 2))

    # Evaluate reconstruction at several fixed dimensions on the same held-out set.
    reconstruction_rows = []
    reconstructions = {}
    for d in sorted(set([1, 2, 5, 10, 20, 30, d95, X.shape[1]])):
        d = min(int(d), X.shape[1], X_train.shape[0])
        model = PCA(n_components=d, svd_solver="full")
        model.fit(X_train)
        Z = model.transform(X_test)
        X_rec = model.inverse_transform(Z)
        # Use cumulative ratio from pca_full; this model's subspace corresponds to first d PCs.
        row = reconstruction_metrics(X_test, X_rec, d, cumulative)
        reconstruction_rows.append(row)
        reconstructions[str(d)] = X_rec

    # Plot 1: cumulative explained variance / elbow.
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    dims = np.arange(1, len(cumulative) + 1)
    ax.plot(dims, cumulative * 100, linewidth=2.3, label="Cumulative explained variance")
    ax.axhline(95, linestyle="--", linewidth=1.2, label="95% target")
    ax.axvline(d95, linestyle=":", linewidth=1.5, label=f"Selected: {d95} components")
    ax.scatter([d95], [cumulative[d95 - 1] * 100], zorder=5)
    ax.set(xlabel="Number of retained components", ylabel="Cumulative variance (%)",
           title="Choosing the number of PCA dimensions")
    ax.set_ylim(0, 101)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_cumulative_explained_variance.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: per-component and cumulative variance for the first 20 PCs.
    n_show = min(20, len(ratios))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    axes[0].bar(np.arange(1, n_show + 1), ratios[:n_show] * 100)
    axes[0].set(title="Variance explained by each PC", xlabel="Principal component", ylabel="Variance (%)")
    axes[0].grid(axis="y", alpha=0.22)
    axes[1].plot(np.arange(1, n_show + 1), cumulative[:n_show] * 100, marker="o")
    axes[1].set(title="Cumulative variance (first 20 PCs)", xlabel="Number of components", ylabel="Variance (%)")
    axes[1].grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT / "02_component_variance.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: original vs reconstruction for a few test digits using 95% PCA.
    n_examples = 6
    fig, axes = plt.subplots(2, n_examples, figsize=(13, 4.5))
    for j in range(n_examples):
        axes[0, j].imshow(img_test[j], cmap="gray_r", vmin=0, vmax=16)
        axes[0, j].set_title(f"Original: {y_test[j]}")
        axes[1, j].imshow(X_test_recovered[j].reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
        axes[1, j].set_title("PCA recovered")
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    fig.suptitle(f"8×8 digits reconstructed with {d95}/{X.shape[1]} components "
                 f"({cumulative[d95 - 1]*100:.2f}% variance)")
    fig.tight_layout()
    fig.savefig(OUT / "03_digit_reconstruction_95pct.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: reconstruction MSE across retained dimensions.
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    xs = [r["n_components"] for r in reconstruction_rows]
    ys = [r["reconstruction_mse"] for r in reconstruction_rows]
    ax.plot(xs, ys, marker="o", linewidth=2)
    ax.set(xlabel="Number of retained components", ylabel="Test reconstruction MSE",
           title="More retained components → lower reconstruction error")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "04_reconstruction_error.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # CSVs.
    variance_rows = [{
        "component": int(i + 1),
        "explained_variance_ratio": float(ratios[i]),
        "cumulative_explained_variance_ratio": float(cumulative[i]),
    } for i in range(len(ratios))]
    write_csv(OUT / "pca_variance_by_component.csv", variance_rows)
    write_csv(OUT / "pca_dimension_selection.csv", dimension_rows)
    write_csv(OUT / "pca_reconstruction_metrics.csv", reconstruction_rows)

    # Payload for HTML: full PCA basis and one test example. Browser does reconstruction only.
    pca_viz = PCA(n_components=X.shape[1], svd_solver="full")
    pca_viz.fit(X_train)
    sample_idx = 0
    sample = X_test[sample_idx]
    sample_scores = pca_viz.transform(sample.reshape(1, -1))[0]
    payload = {
        "dataset": "sklearn.load_digits (8x8, offline teaching dataset)",
        "original_features": int(X.shape[1]),
        "n_samples": int(len(X)),
        "target_digit": int(y_test[sample_idx]),
        "original": np.round(sample, 6).tolist(),
        "mean": np.round(pca_viz.mean_, 8).tolist(),
        "components": np.round(pca_viz.components_, 8).tolist(),
        "scores": np.round(sample_scores, 8).tolist(),
        "explained_variance_ratio": np.round(pca_viz.explained_variance_ratio_, 10).tolist(),
        "cumulative_variance_ratio": np.round(np.cumsum(pca_viz.explained_variance_ratio_), 10).tolist(),
        "d95": int(d95),
        "test_reconstruction_mse_at_95": test_mse_95,
    }
    (BASE / "lesson_8_3_solutions.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    return {
        "X": X, "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "ratios": ratios, "cumulative": cumulative,
        "dimension_rows": dimension_rows, "d95": d95,
        "X_train_reduced": X_train_reduced, "X_test_reduced": X_test_reduced,
        "X_test_recovered": X_test_recovered, "test_mse_95": test_mse_95,
        "reconstruction_rows": reconstruction_rows,
        "pca_95_components": pca_95.n_components_,
    }


def run_mnist_book_example():
    """Optional, network-dependent reproduction of the book's MNIST example."""
    from sklearn.datasets import fetch_openml
    print("Downloading MNIST from OpenML. This requires an internet connection.")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X_train = mnist.data[:60_000].astype(np.float64)
    X_test = mnist.data[60_000:].astype(np.float64)
    pca = PCA(n_components=0.95)
    X_train_reduced = pca.fit_transform(X_train)
    X_test_reduced = pca.transform(X_test)
    X_test_recovered = pca.inverse_transform(X_test_reduced)
    result = {
        "train_original_shape": list(X_train.shape),
        "train_reduced_shape": list(X_train_reduced.shape),
        "test_original_shape": list(X_test.shape),
        "test_reduced_shape": list(X_test_reduced.shape),
        "n_components": int(pca.n_components_),
        "retained_variance": float(np.sum(pca.explained_variance_ratio_)),
        "feature_ratio": float(pca.n_components_ / X_train.shape[1]),
        "test_reconstruction_mse": float(np.mean((X_test - X_test_recovered) ** 2)),
    }
    (OUT / "mnist_95pct_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Book-aligned MNIST result:")
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mnist", action="store_true", help="Also run the book's MNIST 95%% PCA example (downloads from OpenML).")
    args = parser.parse_args()

    r = run_offline_experiment()
    print("Lesson 8.3 — Choosing Dimensions & PCA Compression")
    print(f"Offline dataset: {r['X'].shape[0]} samples × {r['X'].shape[1]} features (sklearn digits, 8×8)")
    print("Dimension selection:")
    for row in r["dimension_rows"]:
        print(f"  target={row['target_variance']:.0%} -> d={row['n_components']:2d} "
              f"(actual={row['actual_cumulative_variance']:.4%})")
    print(f"PCA(n_components=0.95) selected {r['pca_95_components']} components")
    print(f"Test reconstruction MSE at 95%: {r['test_mse_95']:.6f}")
    print("\nReconstruction metrics:")
    for row in r["reconstruction_rows"]:
        print(f"  d={row['n_components']:2d} | retained={row['retained_variance_ratio']:.3%} "
              f"| feature ratio={row['feature_ratio']:.1%} | test MSE={row['reconstruction_mse']:.6f}")
    print(f"\nSaved outputs to: {OUT}")

    if args.mnist:
        run_mnist_book_example()

if __name__ == "__main__":
    main()
