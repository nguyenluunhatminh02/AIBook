#!/usr/bin/env python3
"""Generate solution data for Lesson 9.13: GMM Covariance Types.

Outputs:
- lesson_9_13_solutions.json: All data for interactive HTML lesson
- outputs/gmm_covariance_comparison.png: 2x2 subplot of the four covariance types
- outputs/covariance_metrics.csv: BIC / AIC / ARI / parameter-count table
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

# Set random seed for reproducibility
RANDOM_STATE = 42
N_COMPONENTS = 3
COVARIANCE_TYPES = ["full", "tied", "diag", "spherical"]


def make_dataset():
    """Create three well-separated clusters with different covariance shapes."""
    rng = np.random.default_rng(RANDOM_STATE)
    means = [(-0.4, 0.0), (3.0, 2.4), (6.0, 0.0)]
    covariances = [
        np.array([[1.30, 0.78], [0.78, 1.00]]),
        np.array([[1.05, -0.72], [-0.72, 1.15]]),
        np.array([[0.42, 0.00], [0.00, 1.40]]),
    ]
    sizes = [450, 450, 300]

    samples, labels = [], []
    for cluster_id, (mean, covariance, size) in enumerate(zip(means, covariances, size if False else sizes)):
        samples.append(rng.multivariate_normal(mean, covariance, size=size))
        labels.append(np.full(size, cluster_id, dtype=int))
    return np.vstack(samples), np.concatenate(labels), means, covariances


def estimate_covariance_parameter_count(n_components, n_features, covariance_type):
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


def get_component_covariance(model, component):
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


def add_covariance_ellipse(ax, mean, covariance, *, n_std=2.0, linewidth=1.5):
    """Draw a covariance ellipse; eigenvectors determine axes and rotation."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2 * n_std * np.sqrt(eigenvalues)
    ellipse = Ellipse(xy=mean, width=width, height=height, angle=angle,
                      fill=False, linewidth=linewidth)
    ax.add_patch(ellipse)


# Generate data
X, y_true, true_means, true_covariances = make_dataset()

# Fit one GMM per covariance constraint
models, results = {}, {}
for covariance_type in COVARIANCE_TYPES:
    model = GaussianMixture(
        n_components=N_COMPONENTS,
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
        N_COMPONENTS, X.shape[1], covariance_type
    )
    # k-1 mixture weights + k*n mean parameters + covariance parameters
    total_params = (N_COMPONENTS - 1) + N_COMPONENTS * X.shape[1] + cov_params

    results[covariance_type] = {
        "covariance_type": covariance_type,
        "converged": bool(model.converged_),
        "n_iter": int(model.n_iter_),
        "avg_log_likelihood": float(model.score(X)),
        "bic": float(model.bic(X)),
        "aic": float(model.aic(X)),
        "ari": float(ari),
        "cov_params": int(cov_params),
        "total_params": int(total_params),
        "covariances_shape": list(np.asarray(model.covariances_).shape),
        "weights": np.round(model.weights_, 6).tolist(),
        "means": np.round(model.means_, 6).tolist(),
        "covariances": np.round(np.asarray(model.covariances_), 6).tolist(),
        "labels": y_pred.tolist(),
    }

# Create visualization (one subplot per covariance constraint)
fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
axes = axes.ravel()
for ax, covariance_type in zip(axes, COVARIANCE_TYPES):
    model = models[covariance_type]
    labels = model.predict(X)
    ax.scatter(X[:, 0], X[:, 1], c=labels, s=9, alpha=0.42)
    for component, mean in enumerate(model.means_):
        covariance = get_component_covariance(model, component)
        add_covariance_ellipse(ax, mean, covariance, n_std=2.0)
        ax.scatter(mean[0], mean[1], marker="x", s=80, linewidths=2)
    res = results[covariance_type]
    ax.set_title(
        f"covariance_type='{covariance_type}' | ARI={res['ari']:.3f}\n"
        f"avg log-likelihood={res['avg_log_likelihood']:.3f}"
    )
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(alpha=0.2)

fig.suptitle(
    "Gaussian Mixture Models: covariance constraints\n"
    "Ellipses show the learned 2-standard-deviation covariance contours",
    fontsize=14,
)
fig.savefig("outputs/gmm_covariance_comparison.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# Save CSV with the comparison table
csv_header = "covariance_type,converged,n_iter,avg_log_likelihood,bic,aic,ari,cov_params,total_params"
csv_lines = [csv_header]
for covariance_type in COVARIANCE_TYPES:
    r = results[covariance_type]
    csv_lines.append(
        f"{r['covariance_type']},{r['converged']},{r['n_iter']},"
        f"{r['avg_log_likelihood']:.6f},{r['bic']:.4f},{r['aic']:.4f},"
        f"{r['ari']:.6f},{r['cov_params']},{r['total_params']}"
    )
with open("outputs/covariance_metrics.csv", "w") as f:
    f.write("\n".join(csv_lines) + "\n")

# Best models by BIC / AIC / ARI
bic_order = sorted(COVARIANCE_TYPES, key=lambda t: results[t]["bic"])
aic_order = sorted(COVARIANCE_TYPES, key=lambda t: results[t]["aic"])
ari_order = sorted(COVARIANCE_TYPES, key=lambda t: -results[t]["ari"])

# Compile all data into JSON
solutions = {
    "dataset": {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_true_components": 3,
        "true_cluster_sizes": np.bincount(y_true).tolist(),
        "true_means": np.round(np.array(true_means), 6).tolist(),
        "true_covariances": np.round(np.array(true_covariances), 6).tolist(),
        "X": np.round(X, 6).tolist(),
        "y_true": y_true.tolist(),
    },
    "results": results,
    "ranking": {
        "best_bic": bic_order[0],
        "best_aic": aic_order[0],
        "best_ari": ari_order[0],
        "bic_order": bic_order,
        "aic_order": aic_order,
        "ari_order": ari_order,
    },
    "parameter_example": {
        "n_components": N_COMPONENTS,
        "n_features": 2,
        "weights_params": N_COMPONENTS - 1,
        "mean_params": N_COMPONENTS * 2,
        "cov_params": {
            t: estimate_covariance_parameter_count(N_COMPONENTS, 2, t)
            for t in COVARIANCE_TYPES
        },
        "total_params": {
            t: (N_COMPONENTS - 1) + N_COMPONENTS * 2
            + estimate_covariance_parameter_count(N_COMPONENTS, 2, t)
            for t in COVARIANCE_TYPES
        },
    },
    "terminal_output": {
        "dataset_info": f"X shape: {X.shape}",
        "cluster_sizes": f"True cluster sizes: {np.bincount(y_true).tolist()}",
        "table_header": "type       converged  iterations   avg log-lik          BIC          AIC       ARI  cov params",
        "rows": [
            f"{t:<11}{str(results[t]['converged']):>10}{results[t]['n_iter']:>11d}"
            f"{results[t]['avg_log_likelihood']:>13.4f}{results[t]['bic']:>12.1f}"
            f"{results[t]['aic']:>12.1f}{results[t]['ari']:>9.4f}{results[t]['cov_params']:>11d}"
            for t in COVARIANCE_TYPES
        ],
        "shapes": [
            f"{t:<11}: {tuple(results[t]['covariances_shape'])}" for t in COVARIANCE_TYPES
        ],
        "param_example": [
            f"{t:<11}: covariance={results[t]['cov_params']:>2}, "
            f"total model parameters={results[t]['total_params']:>2}"
            for t in COVARIANCE_TYPES
        ],
        "best_bic": f"Lowest BIC: {bic_order[0]} ({results[bic_order[0]]['bic']:.1f})",
        "best_aic": f"Lowest AIC: {aic_order[0]} ({results[aic_order[0]]['aic']:.1f})",
        "best_ari": f"Highest ARI: {ari_order[0]} ({results[ari_order[0]]['ari']:.4f})",
    },
}

# Save JSON
with open("lesson_9_13_solutions.json", "w") as f:
    json.dump(solutions, f, indent=2)

print("Generated lesson_9_13_solutions.json")
print("Generated outputs/gmm_covariance_comparison.png")
print("Generated outputs/covariance_metrics.csv")
print("\nDataset info:")
print(f"  Samples: {X.shape[0]}")
print(f"  Features: {X.shape[1]}")
print(f"  True cluster sizes: {np.bincount(y_true).tolist()}")
print("\nComparison table:")
print(f"{'type':<11} {'converged':>10} {'iterations':>11} {'avg log-lik':>13} "
      f"{'BIC':>12} {'AIC':>12} {'ARI':>9} {'cov params':>11}")
for t in COVARIANCE_TYPES:
    r = results[t]
    print(f"{t:<11} {str(r['converged']):>10} {r['n_iter']:>11d} "
          f"{r['avg_log_likelihood']:>13.4f} {r['bic']:>12.1f} {r['aic']:>12.1f} "
          f"{r['ari']:>9.4f} {r['cov_params']:>11d}")
print(f"\nLowest BIC: {bic_order[0]}")
print(f"Lowest AIC: {aic_order[0]}")
print(f"Highest ARI: {ari_order[0]}")
