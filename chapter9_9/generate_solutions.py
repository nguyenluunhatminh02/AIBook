#!/usr/bin/env python3
"""Generate solution data for Lesson 9.9: DBSCAN on Two Moons.

Outputs:
- lesson_9_9_solutions.json: All data for interactive HTML lesson
- outputs/dbscan_comparison.png: Visualization plot
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import KNeighborsClassifier

# Set random seed for reproducibility
np.random.seed(42)

# Generate two moons dataset
X, y_true = make_moons(n_samples=1000, noise=0.05, random_state=42)

# Fit DBSCAN models
dbscan_tight = DBSCAN(eps=0.05, min_samples=5).fit(X)
dbscan_wide = DBSCAN(eps=0.20, min_samples=5).fit(X)

# Fit K-Means for comparison
kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
kmeans_labels = kmeans.fit_predict(X)

# Helper function to analyze DBSCAN results
def analyze_dbscan(model, X, y_true, name):
    labels = model.labels_
    core_mask = np.zeros(len(X), dtype=bool)
    core_mask[model.core_sample_indices_] = True
    noise_mask = labels == -1
    border_mask = (~core_mask) & (~noise_mask)
    cluster_ids = sorted(set(labels) - {-1})
    ari = adjusted_rand_score(y_true, labels)

    return {
        "name": name,
        "eps": model.eps,
        "min_samples": model.min_samples,
        "n_clusters": len(cluster_ids),
        "n_noise": int(noise_mask.sum()),
        "n_core": int(core_mask.sum()),
        "n_border": int(border_mask.sum()),
        "ari": float(ari),
        "labels": labels.tolist(),
        "core_mask": core_mask.tolist(),
        "border_mask": border_mask.tolist(),
        "noise_mask": noise_mask.tolist()
    }

# Analyze both DBSCAN models
result_tight = analyze_dbscan(dbscan_tight, X, y_true, "eps=0.05")
result_wide = analyze_dbscan(dbscan_wide, X, y_true, "eps=0.20")

# KNN workaround for predicting new samples
core_points = dbscan_wide.components_
core_labels = dbscan_wide.labels_[dbscan_wide.core_sample_indices_]
knn = KNeighborsClassifier(n_neighbors=50)
knn.fit(core_points, core_labels)

# Test new samples
X_new = np.array([[-0.5, 0.0], [0.0, 0.5], [1.0, -0.1], [2.0, 1.0]])
predicted = knn.predict(X_new)
distances, _ = knn.kneighbors(X_new, n_neighbors=1)
predicted_with_rejection = predicted.copy()
predicted_with_rejection[distances.ravel() > 0.2] = -1

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

# Ground truth
axes[0, 0].scatter(X[:, 0], X[:, 1], c=y_true, s=10, cmap="viridis")
axes[0, 0].set_title("Ground-truth structure (evaluation only)")

# K-Means
axes[0, 1].scatter(X[:, 0], X[:, 1], c=kmeans_labels, s=10, cmap="viridis")
axes[0, 1].set_title(f"K-Means (k=2) | ARI={adjusted_rand_score(y_true, kmeans_labels):.3f}")

# DBSCAN tight
for cluster_id in sorted(set(dbscan_tight.labels_) - {-1}):
    mask = dbscan_tight.labels_ == cluster_id
    core = result_tight["core_mask"]
    border = result_tight["border_mask"]
    axes[1, 0].scatter(X[mask & np.array(core), 0], X[mask & np.array(core), 1],
                       s=11, label=f"Cluster {cluster_id} core")
    axes[1, 0].scatter(X[mask & np.array(border), 0], X[mask & np.array(border), 1],
                       s=19, marker="o", facecolors="none", linewidths=0.8)
noise_mask = np.array(result_tight["noise_mask"])
if noise_mask.any():
    axes[1, 0].scatter(X[noise_mask, 0], X[noise_mask, 1], s=22, marker="x", label="Noise (-1)")
axes[1, 0].set_title(f"DBSCAN eps=0.05 | ARI={result_tight['ari']:.3f}")
axes[1, 0].legend(fontsize=7, loc="best", ncol=2)

# DBSCAN wide
for cluster_id in sorted(set(dbscan_wide.labels_) - {-1}):
    mask = dbscan_wide.labels_ == cluster_id
    core = result_wide["core_mask"]
    border = result_wide["border_mask"]
    axes[1, 1].scatter(X[mask & np.array(core), 0], X[mask & np.array(core), 1],
                       s=11, label=f"Cluster {cluster_id} core")
    axes[1, 1].scatter(X[mask & np.array(border), 0], X[mask & np.array(border), 1],
                       s=19, marker="o", facecolors="none", linewidths=0.8)
noise_mask = np.array(result_wide["noise_mask"])
if noise_mask.any():
    axes[1, 1].scatter(X[noise_mask, 0], X[noise_mask, 1], s=22, marker="x", label="Noise (-1)")
axes[1, 1].set_title(f"DBSCAN eps=0.20 | ARI={result_wide['ari']:.3f}")
axes[1, 1].legend(fontsize=7, loc="best", ncol=2)

for ax in axes.ravel():
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(alpha=0.2)

fig.suptitle("DBSCAN: neighborhood radius changes the clustering", fontsize=14)
fig.savefig("outputs/dbscan_comparison.png", dpi=160)
plt.close(fig)

# Compile all data into JSON
solutions = {
    "dataset": {
        "n_samples": len(X),
        "n_features": X.shape[1],
        "X": X.tolist(),
        "y_true": y_true.tolist()
    },
    "dbscan_tight": result_tight,
    "dbscan_wide": result_wide,
    "kmeans": {
        "n_clusters": 2,
        "inertia": float(kmeans.inertia_),
        "ari": float(adjusted_rand_score(y_true, kmeans_labels)),
        "labels": kmeans_labels.tolist()
    },
    "knn_workaround": {
        "X_new": X_new.tolist(),
        "predicted": predicted.tolist(),
        "distances": distances.ravel().tolist(),
        "predicted_with_rejection": predicted_with_rejection.tolist(),
        "threshold": 0.2,
        "n_neighbors": 50
    },
    "terminal_output": {
        "dataset_info": f"X shape: {X.shape}",
        "dbscan_tight_summary": f"eps=0.05 | clusters={result_tight['n_clusters']:2d} | noise={result_tight['n_noise']:3d} | core={result_tight['n_core']:3d} | border={result_tight['n_border']:3d} | ARI={result_tight['ari']:.4f}",
        "dbscan_wide_summary": f"eps=0.20 | clusters={result_wide['n_clusters']:2d} | noise={result_wide['n_noise']:3d} | core={result_wide['n_core']:3d} | border={result_wide['n_border']:3d} | ARI={result_wide['ari']:.4f}",
        "kmeans_summary": f"K-Means k=2 | inertia={kmeans.inertia_:.4f} | ARI={adjusted_rand_score(y_true, kmeans_labels):.4f}"
    }
}

# Save JSON
with open("lesson_9_9_solutions.json", "w") as f:
    json.dump(solutions, f, indent=2)

print("Generated lesson_9_9_solutions.json")
print("Generated outputs/dbscan_comparison.png")
print("\nDataset info:")
print(f"  Samples: {len(X)}")
print(f"  Features: {X.shape[1]}")
print("\nDBSCAN eps=0.05:")
print(f"  Clusters: {result_tight['n_clusters']}")
print(f"  Noise points: {result_tight['n_noise']}")
print(f"  Core points: {result_tight['n_core']}")
print(f"  Border points: {result_tight['n_border']}")
print(f"  ARI: {result_tight['ari']:.4f}")
print("\nDBSCAN eps=0.20:")
print(f"  Clusters: {result_wide['n_clusters']}")
print(f"  Noise points: {result_wide['n_noise']}")
print(f"  Core points: {result_wide['n_core']}")
print(f"  Border points: {result_wide['n_border']}")
print(f"  ARI: {result_wide['ari']:.4f}")
print("\nK-Means k=2:")
print(f"  Inertia: {kmeans.inertia_:.4f}")
print(f"  ARI: {adjusted_rand_score(y_true, kmeans_labels):.4f}")
