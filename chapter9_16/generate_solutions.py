#!/usr/bin/env python3
"""Generate solution data for Lesson 9.16: Bayesian Gaussian Mixture Models.

Outputs:
- lesson_9_16_solutions.json: All data for interactive HTML lesson
- outputs/bayesian_gmm_comparison.png: Visualization plot
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

# Set random seed for reproducibility
np.random.seed(42)

RANDOM_STATE = 42
MAX_COMPONENTS = 10

def make_gaussian_mixture_data():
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

def fit_models(X):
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
        weight_concentration_prior_type="dirichlet_process",
    )
    ordinary.fit(X)
    bayesian.fit(X)
    return ordinary, bayesian

# Generate data
X, y_true = make_gaussian_mixture_data()
ordinary, bayesian = fit_models(X)

# Analyze results
active_threshold = 0.01
active_components = np.flatnonzero(bayesian.weights_ > active_threshold)
labels_bayesian = bayesian.predict(X)
labels_ordinary = ordinary.predict(X)

# Calculate ARI scores
ari_ordinary = adjusted_rand_score(y_true, labels_ordinary)
ari_bayesian = adjusted_rand_score(y_true, labels_bayesian)

# Get soft probabilities
soft_probs_bayesian = bayesian.predict_proba(X)
soft_probs_ordinary = ordinary.predict_proba(X)

# Find most ambiguous sample (highest entropy in soft probabilities)
entropy_bayesian = -np.sum(soft_probs_bayesian * np.log(soft_probs_bayesian + 1e-10), axis=1)
most_ambiguous_idx = np.argmax(entropy_bayesian)
most_ambiguous_probs = soft_probs_bayesian[most_ambiguous_idx]

# Two moons dataset
X_moons, y_moons_true = make_moons(n_samples=1000, noise=0.05, random_state=RANDOM_STATE)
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

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Ground truth
ax = axes[0, 0]
for label in np.unique(y_true):
    mask = y_true == label
    ax.scatter(X[mask, 0], X[mask, 1], s=11, alpha=0.60, label=f"True component {label + 1}")
ax.set_title("Data: 3 underlying Gaussian components")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.legend(fontsize=8)

# Bayesian GMM assignments
ax = axes[0, 1]
for label in np.unique(labels_bayesian):
    mask = labels_bayesian == label
    if np.any(mask):
        ax.scatter(X[mask, 0], X[mask, 1], s=11, alpha=0.60, label=f"Component {label}")
ax.set_title(f"Bayesian GMM assignments ({len(active_components)} active weights)")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.legend(fontsize=7, ncol=2)

# Weights bar chart
ax = axes[1, 0]
component_ids = np.arange(1, MAX_COMPONENTS + 1)
ax.bar(component_ids, bayesian.weights_)
ax.axhline(active_threshold, linestyle="--", linewidth=1, label=f"Active threshold = {active_threshold}")
ax.set_xticks(component_ids)
ax.set_xlabel("Component index")
ax.set_ylabel("Estimated mixture weight")
ax.set_title("Bayesian GMM: unnecessary components get tiny weights")
ax.legend(fontsize=8)

# Two moons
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
fig.savefig("outputs/bayesian_gmm_comparison.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# Compile all data into JSON
solutions = {
    "dataset": {
        "n_samples": len(X),
        "n_features": X.shape[1],
        "n_true_components": 3,
        "X": X.tolist(),
        "y_true": y_true.tolist()
    },
    "ordinary_gmm": {
        "n_components": MAX_COMPONENTS,
        "converged": bool(ordinary.converged_),
        "n_iter": int(ordinary.n_iter_),
        "weights": ordinary.weights_.tolist(),
        "means": ordinary.means_.tolist(),
        "covariances": ordinary.covariances_.tolist(),
        "labels": labels_ordinary.tolist()
    },
    "bayesian_gmm": {
        "n_components": MAX_COMPONENTS,
        "converged": bool(bayesian.converged_),
        "n_iter": int(bayesian.n_iter_),
        "weights": bayesian.weights_.tolist(),
        "means": bayesian.means_.tolist(),
        "covariances": bayesian.covariances_.tolist(),
        "labels": labels_bayesian.tolist(),
        "active_threshold": active_threshold,
        "n_active_components": len(active_components),
        "active_component_indices": active_components.tolist()
    },
    "soft_probabilities": {
        "bayesian": soft_probs_bayesian.tolist(),
        "ordinary": soft_probs_ordinary.tolist(),
        "most_ambiguous_sample": {
            "index": int(most_ambiguous_idx),
            "point": X[most_ambiguous_idx].tolist(),
            "probabilities": most_ambiguous_probs.tolist(),
            "entropy": float(entropy_bayesian[most_ambiguous_idx])
        }
    },
    "two_moons": {
        "n_samples": len(X_moons),
        "X": X_moons.tolist(),
        "y_true": y_moons_true.tolist(),
        "labels": moon_labels.tolist(),
        "weights": moon_model.weights_.tolist(),
        "n_active_components": moon_active,
        "converged": bool(moon_model.converged_),
        "n_iter": int(moon_model.n_iter_)
    },
    "terminal_output": {
        "dataset_info": f"X shape: {X.shape}",
        "ground_truth": "Ground-truth components used to generate data: 3",
        "max_components": f"Maximum components supplied to each model: {MAX_COMPONENTS}",
        "ordinary_summary": f"Ordinary GMM | converged={ordinary.converged_} | iterations={ordinary.n_iter_} | weights={np.round(ordinary.weights_, 3).tolist()}",
        "bayesian_summary": f"Bayesian GMM | converged={bayesian.converged_} | iterations={bayesian.n_iter_} | weights={np.round(bayesian.weights_, 3).tolist()}",
        "active_components": f"Active components (weight > {active_threshold}): {len(active_components)}",
        "active_indices": f"Active component indices: {active_components.tolist()}",
        "moons_summary": f"Two moons | converged={moon_model.converged_} | iterations={moon_model.n_iter_} | active={moon_active}"
    }
}

# Save JSON
with open("lesson_9_16_solutions.json", "w") as f:
    json.dump(solutions, f, indent=2)

print("Generated lesson_9_16_solutions.json")
print("Generated outputs/bayesian_gmm_comparison.png")
print("\nDataset info:")
print(f"  Samples: {len(X)}")
print(f"  Features: {X.shape[1]}")
print(f"  True components: 3")
print("\nOrdinary GMM:")
print(f"  Converged: {ordinary.converged_}")
print(f"  Iterations: {ordinary.n_iter_}")
print(f"  Weights: {np.round(ordinary.weights_, 3)}")
print("\nBayesian GMM:")
print(f"  Converged: {bayesian.converged_}")
print(f"  Iterations: {bayesian.n_iter_}")
print(f"  Weights: {np.round(bayesian.weights_, 3)}")
print(f"  Active components: {len(active_components)}")
print(f"  Active indices: {active_components.tolist()}")
print("\nMost ambiguous sample:")
print(f"  Index: {most_ambiguous_idx}")
print(f"  Point: {X[most_ambiguous_idx]}")
print(f"  Probabilities: {np.round(most_ambiguous_probs, 3)}")
print(f"  Entropy: {entropy_bayesian[most_ambiguous_idx]:.4f}")
print("\nTwo moons:")
print(f"  Active components: {moon_active}")
print(f"  Converged: {moon_model.converged_}")
