#!/usr/bin/env python3
"""Generate solution data for Lesson 9.15: GMM Component Selection with AIC/BIC.

Outputs:
- lesson_9_15_solutions.json: All data for the interactive HTML lesson
- outputs/01_aic_bic_sweep.png: AIC/BIC curves for k = 1..7
- outputs/02_scatter_ground_truth.png: Synthetic dataset (ground truth, eval only)
- outputs/03_gmm_fit_best_bic.png: Hard assignment of the best-BIC GMM
- outputs/aic_bic_sweep.csv: Sweep table (k, AIC, BIC, loglik, params, ARI)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

# Reproducibility
RANDOM_STATE = 42
N_COMPONENTS_SWEEP = range(1, 8)  # k = 1..7

# ── Dataset: 3 Gaussian generating components (same recipe as lesson script) ──
def make_dataset(random_state=RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    specifications = [
        (500, np.array([0.0, 0.0]), np.array([[0.70, 0.72], [0.72, 1.20]])),
        (500, np.array([-1.4, 1.45]), np.array([[0.65, 0.70], [0.70, 1.15]])),
        (250, np.array([3.4, 1.05]), np.array([[1.15, -0.05], [-0.05, 0.95]])),
    ]
    samples, labels = [], []
    for label, (count, mean, covariance) in enumerate(specifications):
        samples.append(rng.multivariate_normal(mean, covariance, size=count))
        labels.append(np.full(count, label, dtype=int))
    X = np.vstack(samples)
    y = np.concatenate(labels)
    order = rng.permutation(len(X))
    return X[order], y[order]


X, y_true = make_dataset()
n_samples, n_features = X.shape

# ── Fit full-covariance GMMs for k = 1..7 ──
def n_parameters(k, d):
    """Free parameters of a full-covariance GMM: weights + means + covariances."""
    return (k - 1) + k * d + k * d * (d + 1) // 2

sweep = []
models = {}
for k in N_COMPONENTS_SWEEP:
    model = GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=10,
        max_iter=500,
        reg_covar=1e-6,
        random_state=RANDOM_STATE,
    )
    model.fit(X)
    models[k] = model
    aic = float(model.aic(X))
    bic = float(model.bic(X))
    loglik = float(model.score(X) * n_samples)  # score = mean log-likelihood
    n_params = int(n_parameters(k, n_features))
    labels = model.predict(X)
    ari = float(adjusted_rand_score(y_true, labels))
    sweep.append({
        "k": k,
        "aic": round(aic, 2),
        "bic": round(bic, 2),
        "loglik": round(loglik, 2),
        "n_params": n_params,
        "n_iter": int(model.n_iter_),
        "converged": bool(model.converged_),
        "ari": round(ari, 4),
        "weights": [round(float(w), 4) for w in model.weights_],
        "means": [[round(float(v), 4) for v in m] for m in model.means_],
        "hard_labels": labels.tolist(),
    })

aic_values = [row["aic"] for row in sweep]
bic_values = [row["bic"] for row in sweep]
best_aic_row = min(sweep, key=lambda r: r["aic"])
best_bic_row = min(sweep, key=lambda r: r["bic"])
best_aic_k = best_aic_row["k"]
best_bic_k = best_bic_row["k"]

# ── Sanity checks: AIC/BIC formula consistency ──
for row in sweep:
    n = n_parameters(row["k"], n_features)
    expected_aic = round(-2 * row["loglik"] + 2 * n, 2)
    expected_bic = round(-2 * row["loglik"] + n * np.log(n_samples), 2)
    assert abs(expected_aic - row["aic"]) < 0.05, (row["k"], expected_aic, row["aic"])
    assert abs(expected_bic - row["bic"]) < 0.05, (row["k"], expected_bic, row["bic"])

# ── Plots ──
ks = [row["k"] for row in sweep]

# 01 — AIC/BIC sweep curves
fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
axes[0].plot(ks, aic_values, marker="o", color="#1f77b4", label="AIC")
axes[0].axvline(best_aic_k, linestyle="--", alpha=0.75,
                color="#ff7f0e", label=f"Minimum at k={best_aic_k}")
axes[0].set_title(f"AIC (min at k={best_aic_k}) — lower is better")
axes[0].set_xlabel("Number of components (k)")
axes[0].set_ylabel("AIC")
axes[1].plot(ks, bic_values, marker="o", color="#2ca02c", label="BIC")
axes[1].axvline(best_bic_k, linestyle="--", alpha=0.75,
                color="#ff7f0e", label=f"Minimum at k={best_bic_k}")
axes[1].set_title(f"BIC (min at k={best_bic_k}) — lower is better")
axes[1].set_xlabel("Number of components (k)")
axes[1].set_ylabel("BIC")
for ax in axes:
    ax.set_xticks(ks)
    ax.grid(alpha=0.25)
    ax.legend()
fig.suptitle("GMM component selection: AIC and BIC over k = 1..7", fontsize=13)
fig.savefig("outputs/01_aic_bic_sweep.png", dpi=160)
plt.close(fig)

# 02 — Ground-truth scatter (evaluation only)
fig, ax = plt.subplots(figsize=(7.5, 5.5))
scatter = ax.scatter(X[:, 0], X[:, 1], c=y_true, s=10, alpha=0.7, cmap="viridis")
ax.set_title("Synthetic data (3 generating components)")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.grid(alpha=0.2)
fig.colorbar(scatter, ax=ax, label="ground-truth component")
fig.savefig("outputs/02_scatter_ground_truth.png", dpi=160)
plt.close(fig)

# 03 — Best-BIC GMM hard assignment
fig, ax = plt.subplots(figsize=(7.5, 5.5))
best_model = models[best_bic_k]
hard = best_model.predict(X)
ax.scatter(X[:, 0], X[:, 1], c=hard, s=10, alpha=0.7, cmap="viridis")
for i, (mean, weight) in enumerate(zip(best_model.means_, best_model.weights_)):
    ax.scatter(mean[0], mean[1], marker="X", s=140, c="black", zorder=5)
    ax.annotate(f"k={i} (w={weight:.2f})", mean, textcoords="offset points",
                xytext=(8, 8), fontsize=9)
ax.set_title(f"Best-BIC GMM (k={best_bic_k}) hard assignment + component means")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.grid(alpha=0.2)
fig.savefig("outputs/03_gmm_fit_best_bic.png", dpi=160)
plt.close(fig)

# ── CSV ──
with open("outputs/aic_bic_sweep.csv", "w") as f:
    f.write("k,aic,bic,loglik,n_params,n_iter,converged,ari\n")
    for row in sweep:
        f.write(f"{row['k']},{row['aic']},{row['bic']},{row['loglik']},"
                f"{row['n_params']},{row['n_iter']},{row['converged']},{row['ari']}\n")

# ── Terminal output (captured verbatim into the HTML) ──
lines = []
lines.append("=== Environment ===")
import sys, sklearn
lines.append(f"Python: {sys.version.split()[0]}")
lines.append(f"scikit-learn: {sklearn.__version__}")
lines.append(f"Dataset shape: {X.shape}")
lines.append("GMM receives no ground-truth labels (y is evaluation-only).\n")
lines.append("=== Sweep k = 1..7 (covariance_type='full', n_init=10, seed 42) ===")
lines.append(f"{'k':>3} {'AIC':>14} {'BIC':>14} {'loglik':>14} {'params':>7} {'iter':>5} {'ARI':>8}")
for row in sweep:
    lines.append(f"{row['k']:>3d} {row['aic']:>14.2f} {row['bic']:>14.2f} "
                 f"{row['loglik']:>14.2f} {row['n_params']:>7d} "
                 f"{row['n_iter']:>5d} {row['ari']:>8.4f}")
lines.append(f"\nBest AIC k: {best_aic_k} (AIC = {best_aic_row['aic']:.2f})")
lines.append(f"Best BIC k: {best_bic_k} (BIC = {best_bic_row['bic']:.2f})")
lines.append(f"ARI at best AIC k: {best_aic_row['ari']:.4f}")
lines.append(f"ARI at best BIC k: {best_bic_row['ari']:.4f}")
lines.append(f"Ground truth has 3 components; ARI is computed only for evaluation.")
lines.append("Note: lower AIC/BIC is preferred when comparing models on the same data.")
terminal_output = "\n".join(lines)

# ── Compile JSON ──
solutions = {
    "meta": {
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "component_counts": list(N_COMPONENTS_SWEEP),
        "covariance_type": "full",
        "n_init": 10,
        "random_state": RANDOM_STATE,
        "n_true_components": 3,
        "param_formula": "p = (k-1) + k*d + k*d*(d+1)/2, d=2 -> p = 6k - 1",
        "aic_formula": "AIC = -2*logL + 2*p",
        "bic_formula": "BIC = -2*logL + p*ln(n), ln(1250) = 7.1309",
        "true_means": [[0.0, 0.0], [-1.4, 1.45], [3.4, 1.05]],
        "true_sizes": [500, 500, 250],
    },
    "sweep": sweep,
    "best_aic_k": best_aic_k,
    "best_bic_k": best_bic_k,
    "aic_min": best_aic_row["aic"],
    "bic_min": best_bic_row["bic"],
    "points": [[round(float(a), 4), round(float(b), 4), int(c)]
               for a, b, c in zip(X[:, 0], X[:, 1], y_true)],
    "terminal_output": terminal_output,
}

with open("lesson_9_15_solutions.json", "w") as f:
    json.dump(solutions, f, indent=1)

print(terminal_output)
print("\nSaved: lesson_9_15_solutions.json")
print("Saved 3 plots + aic_bic_sweep.csv to outputs/")
