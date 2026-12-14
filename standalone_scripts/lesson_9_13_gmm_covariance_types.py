"""Lesson 9.13 — Comparing covariance types in Gaussian Mixture Models.

Run:
    python lesson_9_13_gmm_covariance_types.py

Dependencies:
    pip install numpy matplotlib scikit-learn

The experiment uses a synthetic 2D dataset with three Gaussian clusters that
have different shapes/orientations. The four covariance constraints are then
compared on exactly the same observations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


RANDOM_STATE = 42
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_PNG = OUTPUT_DIR / "lesson_9_13_gmm_covariance_types.png"


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Create three well-separated clusters with different covariance shapes."""
    rng = np.random.default_rng(RANDOM_STATE)
    means = [(-0.4, 0.0), (3.0, 2.4), (6.0, 0.0)]
    covariances = [
        np.array([[1.30, 0.78], [0.78, 1.00]]),
        np.array([[1.05, -0.72], [-0.72, 1.15]]),
        np.array([[0.42, 0.00], [0.00, 1.40]]),
    ]
    sizes = [450, 450, 300]

    samples = []
    labels = []
    for cluster_id, (mean, covariance, size) in enumerate(
        zip(means, covariances, sizes)
    ):
        samples.append(rng.multivariate_normal(mean, covariance, size=size))
        labels.append(np.full(size, cluster_id, dtype=int))

    return np.vstack(samples), np.concatenate(labels)


def get_component_covariance(model: GaussianMixture, component: int) -> np.ndarray:
    """Return a 2x2 covariance matrix for one component for plotting."""
    covariance = model.covariances_

    if model.covariance_type == "full":
        return covariance[component]
    if model.covariance_type == "tied":
        return covariance
    if model.covariance_type == "diag":
        return np.diag(covariance[component])
    if model.covariance_type == "spherical":
        return np.eye(model.means_.shape[1]) * covariance[component]

    raise ValueError(f"Unsupported covariance_type: {model.covariance_type}")


def add_covariance_ellipse(
    ax: plt.Axes,
    mean: np.ndarray,
    covariance: np.ndarray,
    *,
    n_std: float = 2.0,
    linewidth: float = 1.5,
) -> None:
    """Draw a covariance ellipse; eigenvectors determine axes and rotation."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Protect the visualization against tiny negative values from numerical noise.
    eigenvalues = np.maximum(eigenvalues, 0.0)
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2 * n_std * np.sqrt(eigenvalues)

    ellipse = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        fill=False,
        linewidth=linewidth,
    )
    ax.add_patch(ellipse)


def estimate_covariance_parameter_count(
    n_components: int, n_features: int, covariance_type: str
) -> int:
    """Number of free covariance parameters (symmetric matrices counted once)."""
    if covariance_type == "full":
        return n_components * n_features * (n_features + 1) // 2
    if covariance_type == "tied":
        return n_features * (n_features + 1) // 2
    if covariance_type == "diag":
        return n_components * n_features
    if covariance_type == "spherical":
        return n_components
    raise ValueError(covariance_type)


def main() -> None:
    X, y_true = make_dataset()
    covariance_types = ["full", "tied", "diag", "spherical"]
    models: Dict[str, GaussianMixture] = {}

    print("=== Dataset ===")
    print(f"X shape: {X.shape}")
    print("True cluster sizes:", np.bincount(y_true).tolist())
    print("Ground-truth labels are used only for the post-fit ARI metric.\n")

    print("=== Compare covariance_type values ===")
    header = (
        f"{'type':<11} {'converged':>10} {'iterations':>11} "
        f"{'avg log-lik':>13} {'BIC':>12} {'AIC':>12} {'ARI':>9} {'cov params':>11}"
    )
    print(header)
    print("-" * len(header))

    for covariance_type in covariance_types:
        model = GaussianMixture(
            n_components=3,
            covariance_type=covariance_type,
            n_init=10,
            reg_covar=1e-6,
            random_state=RANDOM_STATE,
        )
        model.fit(X)
        models[covariance_type] = model

        y_pred = model.predict(X)
        ari = adjusted_rand_score(y_true, y_pred)
        cov_params = estimate_covariance_parameter_count(
            n_components=3,
            n_features=X.shape[1],
            covariance_type=covariance_type,
        )
        print(
            f"{covariance_type:<11} {str(model.converged_):>10} "
            f"{model.n_iter_:>11d} {model.score(X):>13.4f} "
            f"{model.bic(X):>12.1f} {model.aic(X):>12.1f} "
            f"{ari:>9.4f} {cov_params:>11d}"
        )

    print("\n=== Covariance array shapes in scikit-learn ===")
    for covariance_type, model in models.items():
        print(f"{covariance_type:<11}: {np.asarray(model.covariances_).shape}")

    print("\n=== Parameter-count example (k=3, n=2) ===")
    for covariance_type in covariance_types:
        cov_params = estimate_covariance_parameter_count(3, 2, covariance_type)
        # k-1 mixture weights + k*n mean parameters + covariance parameters
        total = (3 - 1) + 3 * 2 + cov_params
        print(
            f"{covariance_type:<11}: covariance={cov_params:>2}, "
            f"total model parameters={total:>2}"
        )

    # One subplot per covariance constraint. Cluster labels are arbitrary, so
    # colors are only used to distinguish the components learned by that model.
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    axes = axes.ravel()

    for ax, covariance_type in zip(axes, covariance_types):
        model = models[covariance_type]
        labels = model.predict(X)
        ax.scatter(X[:, 0], X[:, 1], c=labels, s=9, alpha=0.42)

        for component, mean in enumerate(model.means_):
            covariance = get_component_covariance(model, component)
            add_covariance_ellipse(ax, mean, covariance, n_std=2.0)
            ax.scatter(mean[0], mean[1], marker="x", s=80, linewidths=2)

        ari = adjusted_rand_score(y_true, labels)
        ax.set_title(
            f"covariance_type='{covariance_type}' | ARI={ari:.3f}\n"
            f"avg log-likelihood={model.score(X):.3f}"
        )
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.2)

    fig.suptitle(
        "Gaussian Mixture Models: covariance constraints\n"
        "Ellipses show the learned 2-standard-deviation covariance contours",
        fontsize=14,
    )
    fig.savefig(OUTPUT_PNG, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved to: {OUTPUT_PNG}")


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Install with: pip install numpy matplotlib scikit-learn"
        ) from exc
