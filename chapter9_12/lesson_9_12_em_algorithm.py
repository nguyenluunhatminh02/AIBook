#!/usr/bin/env python3
"""Chapter 9, Lesson 12: Gaussian Mixture EM from scratch.

Implements a numerically stable EM algorithm for a full-covariance GMM,
then compares the result with scikit-learn's GaussianMixture.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture


def make_dataset(seed: int = 42):
    """Create a known 3-component 2D Gaussian mixture for a controlled lab."""
    rng = np.random.default_rng(seed)
    specs = [
        (500, np.array([0.0, 0.0]), np.array([[0.70, 0.72], [0.72, 1.20]])),
        (500, np.array([-1.4, 1.45]), np.array([[0.65, 0.70], [0.70, 1.15]])),
        (250, np.array([3.4, 1.05]), np.array([[1.15, -0.05], [-0.05, 0.95]])),
    ]
    xs, ys = [], []
    for label, (n, mean, cov) in enumerate(specs):
        xs.append(rng.multivariate_normal(mean, cov, size=n))
        ys.append(np.full(n, label, dtype=int))
    X = np.vstack(xs)
    y_true = np.concatenate(ys)
    order = rng.permutation(len(X))
    return X[order], y_true[order]


def log_gaussian_pdf(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Return log N(x | mean, cov) for every row in X."""
    n_features = X.shape[1]
    cov = cov + np.eye(n_features) * 1e-6
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError("Covariance matrix must be positive definite.")
    diff = X - mean
    solved = np.linalg.solve(cov, diff.T).T
    mahalanobis = np.sum(diff * solved, axis=1)
    return -0.5 * (n_features * np.log(2.0 * np.pi) + logdet + mahalanobis)


class GaussianMixtureEM:
    """Small teaching implementation of EM for a full-covariance GMM."""

    def __init__(self, n_components: int, max_iter: int = 100,
                 tol: float = 1e-5, reg_covar: float = 1e-6,
                 random_state: int = 42):
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

    def _estimate_log_prob(self, X: np.ndarray) -> np.ndarray:
        columns = []
        for j in range(self.n_components):
            columns.append(
                np.log(self.weights_[j] + 1e-15)
                + log_gaussian_pdf(X, self.means_[j], self.covariances_[j])
            )
        return np.column_stack(columns)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        weighted_log_prob = self._estimate_log_prob(X)
        log_norm = logsumexp(weighted_log_prob, axis=1, keepdims=True)
        return np.exp(weighted_log_prob - log_norm)

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) < self.n_components:
            raise ValueError("X must be 2D and contain at least n_components rows")
        n_samples, n_features = X.shape

        # K-Means provides an informed but still imperfect starting point.
        init = KMeans(n_clusters=self.n_components, n_init=10,
                      random_state=self.random_state).fit(X)
        self.means_ = init.cluster_centers_.copy()
        global_cov = np.cov(X, rowvar=False) + np.eye(n_features) * self.reg_covar
        self.covariances_ = np.repeat(global_cov[None, :, :], self.n_components, axis=0)
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components)

        self.lower_bounds_ = []
        self.mean_history_ = [self.means_.copy()]

        for iteration in range(self.max_iter):
            # E-step: posterior responsibility of each Gaussian for each sample.
            weighted_log_prob = self._estimate_log_prob(X)
            log_norm = logsumexp(weighted_log_prob, axis=1, keepdims=True)
            responsibilities = np.exp(weighted_log_prob - log_norm)
            lower_bound = float(np.mean(log_norm))
            self.lower_bounds_.append(lower_bound)

            # M-step: soft counts, then update mixture weights, means, covariance.
            nk = responsibilities.sum(axis=0) + 10 * np.finfo(float).eps
            self.weights_ = nk / n_samples
            self.means_ = (responsibilities.T @ X) / nk[:, None]

            new_covariances = np.empty((self.n_components, n_features, n_features))
            for j in range(self.n_components):
                diff = X - self.means_[j]
                weighted_diff = diff * responsibilities[:, j:j + 1]
                new_covariances[j] = (weighted_diff.T @ diff) / nk[j]
                new_covariances[j] += np.eye(n_features) * self.reg_covar
            self.covariances_ = new_covariances
            self.mean_history_.append(self.means_.copy())

            if iteration > 0 and abs(self.lower_bounds_[-1] - self.lower_bounds_[-2]) < self.tol:
                break

        # Evaluate final log likelihood using the final parameters.
        final_log_norm = logsumexp(self._estimate_log_prob(X), axis=1)
        self.final_lower_bound_ = float(np.mean(final_log_norm))
        self.n_iter_ = len(self.lower_bounds_)
        self.responsibilities_ = self.predict_proba(X)
        self.labels_ = np.argmax(self.responsibilities_, axis=1)
        self.converged_ = (
            self.n_iter_ < self.max_iter
            and abs(self.lower_bounds_[-1] - self.lower_bounds_[-2]) < self.tol
        ) if self.n_iter_ > 1 else False
        return self


def plot_results(X, y_true, model, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)

    # Left: final MAP assignments and learned means.
    labels = model.labels_
    axes[0].scatter(X[:, 0], X[:, 1], c=labels, s=10, alpha=0.48)
    axes[0].scatter(model.means_[:, 0], model.means_[:, 1],
                    marker="X", s=180, edgecolors="black", linewidths=1.0)
    axes[0].set_title("Final GMM assignments (argmax responsibility)")
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[0].grid(alpha=0.2)

    # Right: mean log-likelihood improvement over EM iterations.
    axes[1].plot(np.arange(1, len(model.lower_bounds_) + 1),
                 model.lower_bounds_, marker="o")
    axes[1].set_title("EM: mean log-likelihood by E-step")
    axes[1].set_xlabel("EM iteration")
    axes[1].set_ylabel("Mean log-likelihood")
    axes[1].grid(alpha=0.25)

    fig.suptitle("Gaussian Mixture Model – Expectation-Maximization", fontsize=14)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "lesson_9_12_em_algorithm.png")
    args = parser.parse_args()

    X, y_true = make_dataset(args.seed)
    print("=== Dataset ===")
    print(f"X shape: {X.shape}")
    print("Ground-truth labels are not passed to either GMM model.")

    em = GaussianMixtureEM(
        n_components=3, max_iter=100, tol=1e-5,
        reg_covar=1e-6, random_state=args.seed
    ).fit(X)

    sklearn_gm = GaussianMixture(
        n_components=3, covariance_type="full", n_init=10,
        max_iter=200, tol=1e-5, random_state=args.seed,
        reg_covar=1e-6
    ).fit(X)

    print("\n=== EM from scratch ===")
    print(f"Iterations: {em.n_iter_}")
    print(f"Converged (tolerance test): {em.converged_}")
    print(f"Final mean log-likelihood: {em.final_lower_bound_:.6f}")
    print("Weights:", np.round(em.weights_, 4))
    print("Means:\n", np.round(em.means_, 3))
    print("\nResponsibilities for first 5 samples:")
    print(np.round(em.responsibilities_[:5], 3))
    print("Responsibility row sums:", np.round(em.responsibilities_[:5].sum(axis=1), 6))

    print("\n=== Compare with scikit-learn GaussianMixture ===")
    print(f"scikit-learn iterations: {sklearn_gm.n_iter_}")
    print(f"scikit-learn converged: {sklearn_gm.converged_}")
    print(f"scikit-learn mean log-likelihood: {sklearn_gm.score(X):.6f}")
    print("scikit-learn weights:", np.round(sklearn_gm.weights_, 4))
    print("\nPost-fit ARI (scratch EM):", f"{adjusted_rand_score(y_true, em.labels_):.4f}")
    print("Post-fit ARI (scikit-learn):", f"{adjusted_rand_score(y_true, sklearn_gm.predict(X)):.4f}")

    plot_results(X, y_true, em, args.output)
    print(f"\nSaved plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
