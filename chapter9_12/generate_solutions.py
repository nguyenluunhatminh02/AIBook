#!/usr/bin/env python3
"""Generate solution data for Lesson 9.12: Gaussian Mixture EM from Scratch.

Outputs:
- lesson_9_12_solutions.json: all data for the interactive HTML lesson
- outputs/01_em_assignments.png: MAP assignments + learned means vs ground truth
- outputs/02_em_convergence.png: mean log-likelihood curve over EM iterations
- outputs/03_responsibility_uncertainty.png: max-responsibility (confidence) map
- outputs/em_convergence.csv: iteration / mean log-likelihood table
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 42
N_COMPONENTS = 3
MAX_ITER = 100
TOL = 1e-5
REG_COVAR = 1e-6


def make_dataset(seed: int = SEED):
    """Known 3-component 2D Gaussian mixture for a controlled lab."""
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
    return X[order], y_true[order], specs


def log_gaussian_pdf(X, mean, cov):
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
    """Teaching implementation of EM for a full-covariance GMM."""

    def __init__(self, n_components, max_iter=MAX_ITER, tol=TOL,
                 reg_covar=REG_COVAR, random_state=SEED):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

    def _estimate_log_prob(self, X):
        columns = []
        for j in range(self.n_components):
            columns.append(
                np.log(self.weights_[j] + 1e-15)
                + log_gaussian_pdf(X, self.means_[j], self.covariances_[j])
            )
        return np.column_stack(columns)

    def predict_proba(self, X):
        weighted_log_prob = self._estimate_log_prob(X)
        log_norm = logsumexp(weighted_log_prob, axis=1, keepdims=True)
        return np.exp(weighted_log_prob - log_norm)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape

        init = KMeans(n_clusters=self.n_components, n_init=10,
                      random_state=self.random_state).fit(X)
        self.means_ = init.cluster_centers_.copy()
        global_cov = np.cov(X, rowvar=False) + np.eye(n_features) * self.reg_covar
        self.covariances_ = np.repeat(global_cov[None, :, :], self.n_components, axis=0)
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components)

        self.lower_bounds_ = []

        for iteration in range(self.max_iter):
            # E-step
            weighted_log_prob = self._estimate_log_prob(X)
            log_norm = logsumexp(weighted_log_prob, axis=1, keepdims=True)
            responsibilities = np.exp(weighted_log_prob - log_norm)
            self.lower_bounds_.append(float(np.mean(log_norm)))

            # M-step
            nk = responsibilities.sum(axis=0) + 10 * np.finfo(float).eps
            self.weights_ = nk / n_samples
            self.means_ = (responsibilities.T @ X) / nk[:, None]
            new_cov = np.empty((self.n_components, n_features, n_features))
            for j in range(self.n_components):
                diff = X - self.means_[j]
                weighted_diff = diff * responsibilities[:, j:j + 1]
                new_cov[j] = (weighted_diff.T @ diff) / nk[j]
                new_cov[j] += np.eye(n_features) * self.reg_covar
            self.covariances_ = new_cov

            if iteration > 0 and abs(self.lower_bounds_[-1] - self.lower_bounds_[-2]) < self.tol:
                break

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


def entropy_rows(R):
    R = np.clip(R, 1e-12, 1.0)
    return -np.sum(R * np.log(R), axis=1)


def r(x, nd=6):
    """Round float / nested structure for JSON."""
    if isinstance(x, (list, tuple)):
        return [r(v, nd) for v in x]
    if isinstance(x, (np.floating, float)):
        return round(float(x), nd)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    return x


def main():
    X, y_true, specs = make_dataset(SEED)
    n_samples = len(X)
    print("=== Dataset ===")
    print(f"X shape: {X.shape}  class counts: "
          f"{[int((y_true == i).sum()) for i in range(N_COMPONENTS)]}")
    print("Ground-truth labels are NOT passed to either GMM model.")

    em = GaussianMixtureEM(n_components=N_COMPONENTS).fit(X)
    gm = GaussianMixture(
        n_components=N_COMPONENTS, covariance_type="full", n_init=10,
        max_iter=200, tol=TOL, random_state=SEED, reg_covar=REG_COVAR,
    ).fit(X)

    ari_em = float(adjusted_rand_score(y_true, em.labels_))
    ari_gm = float(adjusted_rand_score(y_true, gm.predict(X)))
    R = em.responsibilities_
    max_resp = R.max(axis=1)
    ent = entropy_rows(R)
    amb_idx = int(np.argmin(max_resp))
    row_err = float(np.max(np.abs(R.sum(axis=1) - 1.0)))

    print("\n=== EM from scratch ===")
    print(f"Iterations: {em.n_iter_}   converged: {em.converged_}")
    print(f"Mean log-likelihood: first {em.lower_bounds_[0]:.6f} "
          f"-> last {em.lower_bounds_[-1]:.6f}")
    print(f"Final mean log-likelihood (re-evaluated): {em.final_lower_bound_:.6f}")
    print("Weights:", np.round(em.weights_, 4))
    print("Means:\n", np.round(em.means_, 3))
    print(f"ARI (scratch EM): {ari_em:.4f}")

    print("\n=== scikit-learn GaussianMixture ===")
    print(f"Iterations: {gm.n_iter_}   converged: {gm.converged_}")
    print(f"Mean log-likelihood: {gm.score(X):.6f}")
    print("Weights:", np.round(gm.weights_, 4))
    print(f"ARI (sklearn): {ari_gm:.4f}")

    print("\n=== Responsibilities ===")
    print(f"max |row_sum - 1| = {row_err:.2e}")
    print(f"mean max-responsibility = {max_resp.mean():.4f}, "
          f"min = {max_resp.min():.4f}")
    print(f"points with max-resp < 0.8: {int((max_resp < 0.8).sum())}, "
          f"< 0.9: {int((max_resp < 0.9).sum())}")
    print(f"Most ambiguous sample #{amb_idx}: x = "
          f"{np.round(X[amb_idx], 3).tolist()}, "
          f"resp = {np.round(R[amb_idx], 4).tolist()}, "
          f"true label = {int(y_true[amb_idx])}, "
          f"pred = {int(em.labels_[amb_idx])}")

    # ── JSON ──
    data = {
        "meta": {
            "n_samples": int(n_samples),
            "n_features": 2,
            "n_components": N_COMPONENTS,
            "seed": SEED,
            "class_names": ["Gaussian 0", "Gaussian 1", "Gaussian 2"],
            "true_counts": [int((y_true == i).sum()) for i in range(N_COMPONENTS)],
            "true_weights": r([n / n_samples for n, _, _ in specs]),
            "true_means": r([m.tolist() for _, m, _ in specs]),
            "true_covariances": r([c.tolist() for _, _, c in specs]),
            "init": "KMeans k=3, n_init=10, random_state=42",
            "max_iter": MAX_ITER,
            "tol": TOL,
            "reg_covar": REG_COVAR,
            "note": "y_true chỉ dùng để đánh giá và vẽ so sánh, không đưa vào fit",
        },
        "points": r([[float(p[0]), float(p[1]), int(y)] for p, y in zip(X, y_true)]),
        "responsibilities": r(R.tolist()),
        "em": {
            "n_iter": em.n_iter_,
            "converged": em.converged_,
            "lower_bounds_history": r(em.lower_bounds_),
            "first_log_likelihood": r(em.lower_bounds_[0]),
            "last_log_likelihood": r(em.lower_bounds_[-1]),
            "final_mean_log_likelihood": r(em.final_lower_bound_),
            "weights": r(em.weights_.tolist()),
            "means": r(em.means_.tolist()),
            "covariances": r(em.covariances_.tolist()),
        },
        "sklearn": {
            "n_iter": gm.n_iter_,
            "converged": bool(gm.converged_),
            "mean_log_likelihood": r(gm.score(X)),
            "weights": r(gm.weights_.tolist()),
            "means": r(gm.means_.tolist()),
            "covariances": r(gm.covariances_.tolist()),
        },
        "comparison": {
            "ari_em": r(ari_em, 4),
            "ari_sklearn": r(ari_gm, 4),
            "ari_delta": r(abs(ari_em - ari_gm), 4),
            "loglik_delta": r(gm.score(X) - em.final_lower_bound_),
            "max_weight_diff": r(float(np.max(np.abs(em.weights_ - gm.weights_)))),
            "max_mean_diff": r(float(np.max(np.abs(em.means_ - gm.means_)))),
            "weight_sum_error": r(abs(float(em.weights_.sum()) - 1.0)),
        },
        "ambiguous": {
            "index": amb_idx,
            "features": r(X[amb_idx].tolist()),
            "true_label": int(y_true[amb_idx]),
            "pred_label": int(em.labels_[amb_idx]),
            "responsibilities": r(R[amb_idx].tolist()),
            "max_responsibility": r(float(max_resp[amb_idx])),
            "entropy": r(float(ent[amb_idx])),
        },
        "responsibility_stats": {
            "mean_max": r(float(max_resp.mean())),
            "min_max": r(float(max_resp.min())),
            "mean_entropy": r(float(ent.mean())),
            "n_below_0_8": int((max_resp < 0.8).sum()),
            "n_below_0_9": int((max_resp < 0.9).sum()),
            "row_sum_max_error": r(row_err, 12),
        },
        "demo_first5": [
            {
                "features": r(X[i].tolist()),
                "true_label": int(y_true[i]),
                "pred_label": int(em.labels_[i]),
                "responsibilities": r(R[i].tolist()),
            }
            for i in range(5)
        ],
    }

    json_path = HERE / "lesson_9_12_solutions.json"
    json_path.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ": ")),
        encoding="utf-8",
    )
    print(f"\nSaved: {json_path.name} ({json_path.stat().st_size} bytes)")

    # ── CSV: convergence curve ──
    csv_path = OUT / "em_convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "mean_log_likelihood"])
        for i, v in enumerate(em.lower_bounds_, start=1):
            w.writerow([i, f"{v:.6f}"])
    print(f"Saved: outputs/em_convergence.csv ({len(em.lower_bounds_)} rows)")

    # ── Plot 1: MAP assignments vs ground truth ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    cmap = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    colors_pred = [cmap[i] for i in em.labels_]
    axes[0].scatter(X[:, 0], X[:, 1], c=colors_pred, s=9, alpha=0.55)
    axes[0].scatter(em.means_[:, 0], em.means_[:, 1], marker="X", s=200,
                    edgecolors="black", linewidths=1.1, zorder=5)
    axes[0].set_title(f"EM from scratch — MAP assignments (ARI={ari_em:.4f})")
    axes[0].set_xlabel("Feature 1")
    axes[0].set_ylabel("Feature 2")
    axes[0].grid(alpha=0.2)

    colors_true = [cmap[i] for i in y_true]
    axes[1].scatter(X[:, 0], X[:, 1], c=colors_true, s=9, alpha=0.55)
    axes[1].set_title("Ground truth (evaluation only — never used in fit)")
    axes[1].set_xlabel("Feature 1")
    axes[1].set_ylabel("Feature 2")
    axes[1].grid(alpha=0.2)
    fig.suptitle("Gaussian Mixture EM — final assignments", fontsize=14)
    fig.savefig(OUT / "01_em_assignments.png", dpi=160)
    plt.close(fig)

    # ── Plot 2: convergence curve ──
    fig, ax = plt.subplots(figsize=(8.4, 5.0), constrained_layout=True)
    iters = np.arange(1, len(em.lower_bounds_) + 1)
    ax.plot(iters, em.lower_bounds_, marker="o", markersize=4.5, linewidth=1.8)
    ax.set_title("EM lower bound (mean log-likelihood) by iteration")
    ax.set_xlabel("EM iteration (E-step)")
    ax.set_ylabel("Mean log-likelihood")
    ax.grid(alpha=0.25)
    ax.annotate(f"iter 1: {em.lower_bounds_[0]:.4f}",
                xy=(1, em.lower_bounds_[0]),
                xytext=(max(iters) * 0.30, em.lower_bounds_[0]),
                arrowprops=dict(arrowstyle="->", color="#5d6675"), fontsize=9)
    ax.annotate(f"iter {em.n_iter_}: {em.lower_bounds_[-1]:.4f}",
                xy=(em.n_iter_, em.lower_bounds_[-1]),
                xytext=(max(iters) * 0.45, em.lower_bounds_[-1]),
                arrowprops=dict(arrowstyle="->", color="#5d6675"), fontsize=9)
    fig.savefig(OUT / "02_em_convergence.png", dpi=160)
    plt.close(fig)

    # ── Plot 3: responsibility confidence map ──
    fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
    sc = ax.scatter(X[:, 0], X[:, 1], c=max_resp, s=11, cmap="viridis",
                    vmin=0.5, vmax=1.0)
    ax.scatter(em.means_[:, 0], em.means_[:, 1], marker="X", s=200,
               edgecolors="white", linewidths=1.1, zorder=5)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("max responsibility (confidence)")
    ax.set_title("Soft clustering — confidence of the most responsible Gaussian")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(alpha=0.2)
    fig.savefig(OUT / "03_responsibility_uncertainty.png", dpi=160)
    plt.close(fig)

    print("Saved 3 plots to outputs")

    # ── sanity assertions ──
    assert abs(sum(data["em"]["weights"]) - 1) < 1e-6
    assert row_err < 1e-9
    assert all(b >= a - 1e-12 for a, b in zip(em.lower_bounds_, em.lower_bounds_[1:]))
    print("Sanity checks passed: weights sum to 1, row sums ~1, lower bound monotone.")


if __name__ == "__main__":
    main()
