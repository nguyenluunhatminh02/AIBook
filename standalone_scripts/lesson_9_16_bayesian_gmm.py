#!/usr/bin/env python3
"""Lesson 9.16 - Bayesian Gaussian Mixture Models.

Demonstrates:
1) Over-specifying n_components for an ellipsoidal Gaussian-mixture dataset.
2) BayesianGaussianMixture assigning near-zero weights to unnecessary components.
3) A limitation: BGM still represents clusters as Gaussian/ellipsoidal pieces,
   so it does not naturally recover the two non-elliptical half-moon shapes.

Run:
    pip install numpy matplotlib scikit-learn
    python lesson_9_16_bayesian_gmm.py
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

RANDOM_STATE = 42
MAX_COMPONENTS = 10


def make_gaussian_mixture_data() -> tuple[np.ndarray, np.ndarray]:
    """Create 3 Gaussian blobs with different covariance shapes and sizes."""
    rng = np.random.default_rng(RANDOM_STATE)
    x1 = rng.multivariate_normal(
        [0.0, 0.0], [[0.70, 0.72], [0.72, 1.20]], size=500
    )
    x2 = rng.multivariate_normal(
        [-1.4, 1.45], [[0.65, 0.70], [0.70, 1.15]], size=500
    )
    x3 = rng.multivariate_normal(
        [3.4, 1.05], [[1.15, -0.05], [-0.05, 0.95]], size=250
    )
    X = np.vstack([x1, x2, x3])
    y_true = np.repeat([0, 1, 2], [len(x1), len(x2), len(x3)])
    return X, y_true


def fit_models(X: np.ndarray) -> tuple[GaussianMixture, BayesianGaussianMixture]:
    """Fit ordinary GMM and Bayesian GMM with an intentionally high K."""
    ordinary = GaussianMixture(
        n_components=MAX_COMPONENTS,
        covariance_type="full",
        n_init=10,
        random_state=RANDOM_STATE,
        reg_covar=1e-5,
    )
    bayesian = BayesianGaussianMixture(
        n_components=MAX_COMPONENTS,
        covariance_type="full",
        n_init=10,
        random_state=RANDOM_STATE,
        reg_covar=1e-5,
        max_iter=500,
        # The default prior type is Dirichlet process; set it explicitly
        # so the teaching example is clear and reproducible.
        weight_concentration_prior_type="dirichlet_process",
    )
    ordinary.fit(X)
    bayesian.fit(X)
    return ordinary, bayesian


def main() -> None:
    X, y_true = make_gaussian_mixture_data()
    ordinary, bayesian = fit_models(X)

    # Book-style demonstration: estimate the effective number of components
    # by examining which weights are not close to zero.
    active_threshold = 0.01
    active_components = np.flatnonzero(bayesian.weights_ > active_threshold)
    labels_bayesian = bayesian.predict(X)

    X_moons, _ = make_moons(n_samples=1_000, noise=0.05, random_state=RANDOM_STATE)
    moon_model = BayesianGaussianMixture(
        n_components=MAX_COMPONENTS,
        covariance_type="full",
        n_init=10,
        random_state=RANDOM_STATE,
        reg_covar=1e-5,
        max_iter=500,
        weight_concentration_prior_type="dirichlet_process",
    )
    moon_model.fit(X_moons)
    moon_labels = moon_model.predict(X_moons)
    moon_active = int(np.sum(moon_model.weights_ > active_threshold))

    print("=== Ellipsoidal Gaussian-mixture dataset ===")
    print(f"X shape: {X.shape}")
    print("Ground-truth components used to generate data: 3")
    print("Maximum components supplied to each model:", MAX_COMPONENTS)
    print()
    print("Ordinary GaussianMixture")
    print("  converged:", ordinary.converged_)
    print("  iterations:", ordinary.n_iter_)
    print("  fitted components:", ordinary.n_components)
    print("  weights:", np.round(ordinary.weights_, 3))
    print()
    print("BayesianGaussianMixture")
    print("  converged:", bayesian.converged_)
    print("  iterations:", bayesian.n_iter_)
    print("  weights:", np.round(bayesian.weights_, 3))
    print(f"  active components (weight > {active_threshold}): {len(active_components)}")
    print("  active component indices:", active_components.tolist())
    print()
    print("=== Non-ellipsoidal two-moons dataset ===")
    print("  converged:", moon_model.converged_)
    print("  iterations:", moon_model.n_iter_)
    print("  weights:", np.round(moon_model.weights_, 3))
    print(f"  active components (weight > {active_threshold}): {moon_active}")
    print("  Note: these Gaussian pieces do not recover the two moon-shaped clusters as two components.")

    # Plot results.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    for label in np.unique(y_true):
        mask = y_true == label
        ax.scatter(X[mask, 0], X[mask, 1], s=11, alpha=0.60, label=f"True component {label + 1}")
    ax.set_title("Data: 3 underlying Gaussian components")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for label in np.unique(labels_bayesian):
        mask = labels_bayesian == label
        if np.any(mask):
            ax.scatter(X[mask, 0], X[mask, 1], s=11, alpha=0.60, label=f"Component {label}")
    ax.set_title(f"Bayesian GMM assignments ({len(active_components)} active weights)")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.legend(fontsize=7, ncol=2)

    ax = axes[1, 0]
    component_ids = np.arange(1, MAX_COMPONENTS + 1)
    ax.bar(component_ids, bayesian.weights_)
    ax.axhline(active_threshold, linestyle="--", linewidth=1, label=f"Active threshold = {active_threshold}")
    ax.set_xticks(component_ids)
    ax.set_xlabel("Component index")
    ax.set_ylabel("Estimated mixture weight")
    ax.set_title("Bayesian GMM: unnecessary components get tiny weights")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for label in np.unique(moon_labels):
        mask = moon_labels == label
        if np.any(mask):
            ax.scatter(X_moons[mask, 0], X_moons[mask, 1], s=11, alpha=0.60, label=f"Gaussian piece {label}")
    ax.set_title(f"Two moons: BGM uses {moon_active} active Gaussian pieces")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.legend(fontsize=7, ncol=2)

    fig.suptitle("Bayesian Gaussian Mixture Models", fontsize=15)
    fig.tight_layout()
    output_path = Path(__file__).with_suffix(".png")
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    print()
    print("Plot saved to:", output_path)
    plt.close(fig)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        main()
