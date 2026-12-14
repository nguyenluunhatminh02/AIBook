#!/usr/bin/env python3
"""Lesson 9.15: Select Gaussian Mixture components with AIC and BIC.

Run:
    python lesson_9_15_gmm_aic_bic.py

Dependencies:
    pip install numpy matplotlib scikit-learn
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures; works without a desktop display.
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.mixture import GaussianMixture


RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).resolve().parent


def make_dataset(random_state: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """Create a 2D dataset generated from three Gaussian components."""
    rng = np.random.default_rng(random_state)
    specifications = [
        (500, np.array([0.0, 0.0]), np.array([[0.70, 0.72], [0.72, 1.20]])),
        (500, np.array([-1.4, 1.45]), np.array([[0.65, 0.70], [0.70, 1.15]])),
        (250, np.array([3.4, 1.05]), np.array([[1.15, -0.05], [-0.05, 0.95]])),
    ]

    samples: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for label, (count, mean, covariance) in enumerate(specifications):
        samples.append(rng.multivariate_normal(mean, covariance, size=count))
        labels.append(np.full(count, label, dtype=int))

    X = np.vstack(samples)
    y = np.concatenate(labels)
    order = rng.permutation(len(X))
    return X[order], y[order]


def fit_and_score(
    X: np.ndarray,
    component_counts: range,
) -> tuple[list[GaussianMixture], np.ndarray, np.ndarray]:
    """Fit full-covariance GMMs and calculate their information criteria."""
    models: list[GaussianMixture] = []
    aic_scores: list[float] = []
    bic_scores: list[float] = []

    for k in component_counts:
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=10,
            max_iter=500,
            reg_covar=1e-6,
            random_state=RANDOM_STATE,
        )
        model.fit(X)
        models.append(model)
        aic_scores.append(model.aic(X))
        bic_scores.append(model.bic(X))

    return models, np.asarray(aic_scores), np.asarray(bic_scores)


def create_plot(
    X: np.ndarray,
    y: np.ndarray,
    models: list[GaussianMixture],
    aic: np.ndarray,
    bic: np.ndarray,
    component_counts: np.ndarray,
    best_aic_k: int,
    best_bic_k: int,
    output_path: Path,
) -> None:
    """Create a plot showing source data and AIC/BIC model selection."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)

    # Ground-truth colors are used only to visualize how the synthetic data
    # was generated. The GMM fitting procedure never receives y.
    axes[0].scatter(X[:, 0], X[:, 1], c=y, s=11, alpha=0.65)
    axes[0].set_title("Synthetic data (3 generating components)")
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[0].grid(alpha=0.2)

    axes[1].plot(component_counts, aic, marker="o", label="AIC")
    axes[1].axvline(best_aic_k, linestyle="--", alpha=0.75,
                    label=f"Minimum at k={best_aic_k}")
    axes[1].set_title("AIC: lower is better")
    axes[1].set_xlabel("Number of components (k)")
    axes[1].set_ylabel("AIC")
    axes[1].set_xticks(component_counts)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    axes[2].plot(component_counts, bic, marker="o", label="BIC")
    axes[2].axvline(best_bic_k, linestyle="--", alpha=0.75,
                    label=f"Minimum at k={best_bic_k}")
    axes[2].set_title("BIC: lower is better")
    axes[2].set_xlabel("Number of components (k)")
    axes[2].set_ylabel("BIC")
    axes[2].set_xticks(component_counts)
    axes[2].grid(alpha=0.25)
    axes[2].legend()

    fig.suptitle("Gaussian Mixture Model: Choosing k with AIC and BIC", fontsize=14)
    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    X, y = make_dataset()
    component_counts = np.arange(1, 8)
    models, aic, bic = fit_and_score(X, range(1, 8))

    best_aic_index = int(np.argmin(aic))
    best_bic_index = int(np.argmin(bic))
    best_aic_k = int(component_counts[best_aic_index])
    best_bic_k = int(component_counts[best_bic_index])

    print("=== Environment ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"Dataset shape: {X.shape}")
    print("The GMM models do not receive the synthetic ground-truth labels.\n")

    print("=== Compare number of Gaussian components ===")
    print(f"{'k':>3} {'AIC':>14} {'BIC':>14} {'converged':>12} {'iterations':>12}")
    for k, model, aic_value, bic_value in zip(component_counts, models, aic, bic):
        print(
            f"{k:>3d} {aic_value:>14.2f} {bic_value:>14.2f} "
            f"{str(model.converged_):>12} {model.n_iter_:>12d}"
        )

    print("\n=== Selected models ===")
    print(f"Best AIC k: {best_aic_k}")
    print(f"Best BIC k: {best_bic_k}")
    print(f"AIC minimum: {aic[best_aic_index]:.2f}")
    print(f"BIC minimum: {bic[best_bic_index]:.2f}")
    print("\nNote: lower AIC/BIC is preferred when comparing models on the same dataset.")

    plot_path = OUTPUT_DIR / "lesson_9_15_gmm_aic_bic.png"
    create_plot(
        X, y, models, aic, bic, component_counts,
        best_aic_k, best_bic_k, plot_path
    )
    print(f"\nPlot saved to: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
