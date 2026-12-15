#!/usr/bin/env python3
"""Generate solution data for Lesson 9.7: Semi-supervised learning with K-Means label propagation.

Outputs:
- lesson_9_7_solutions.json: All data for interactive HTML lesson
- outputs/lesson_9_7_semi_supervised.png: Visualization plot
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score

OUTPUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42
N_CLUSTERS = 50
N_LABELED = 50
PERCENTILE_CLOSEST = 99


def make_classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=10_000, random_state=RANDOM_STATE)


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    digits = load_digits()
    X_digits, y_digits = digits.data, digits.target

    # The book's dataset split: digits is already shuffled.
    X_train, y_train = X_digits[:1400], y_digits[:1400]
    X_test, y_test = X_digits[1400:], y_digits[1400:]

    print("=== Dataset ===")
    print(f"Full X shape: {X_digits.shape}")
    print(f"Train X shape: {X_train.shape}")
    print(f"Test X shape: {X_test.shape}")
    print("K-Means receives X_train only; no labels are passed to it.")

    # Baseline: pretend only the first 50 shuffled training examples are labeled.
    baseline = make_classifier()
    baseline.fit(X_train[:N_LABELED], y_train[:N_LABELED])
    baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test))

    # Cluster the unlabeled training feature vectors.
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE)
    distances_to_centroids = kmeans.fit_transform(X_train)

    # Pick the closest training example to each centroid.
    representative_indices = np.argmin(distances_to_centroids, axis=0)
    X_representative = X_train[representative_indices]

    # Simulate a human annotator labeling only these 50 representative images.
    y_representative = y_train[representative_indices]

    representative_model = make_classifier()
    representative_model.fit(X_representative, y_representative)
    representative_accuracy = accuracy_score(
        y_test, representative_model.predict(X_test)
    )

    # Propagate each representative's human-provided label to its cluster.
    y_train_propagated = np.empty(len(X_train), dtype=np.int64)
    for cluster_id in range(N_CLUSTERS):
        y_train_propagated[kmeans.labels_ == cluster_id] = y_representative[cluster_id]

    propagated_model = make_classifier()
    propagated_model.fit(X_train, y_train_propagated)
    propagated_accuracy = accuracy_score(
        y_test, propagated_model.predict(X_test)
    )

    # Keep only the closest 99% of samples in each cluster.
    closest_distances = distances_to_centroids[
        np.arange(len(X_train)), kmeans.labels_
    ].copy()

    for cluster_id in range(N_CLUSTERS):
        in_cluster = kmeans.labels_ == cluster_id
        cluster_distances = closest_distances[in_cluster]
        cutoff = np.percentile(cluster_distances, PERCENTILE_CLOSEST)
        above_cutoff = closest_distances > cutoff
        closest_distances[in_cluster & above_cutoff] = -1

    partially_propagated_mask = closest_distances != -1
    X_partial = X_train[partially_propagated_mask]
    y_partial = y_train_propagated[partially_propagated_mask]

    partial_model = make_classifier()
    partial_model.fit(X_partial, y_partial)
    partial_accuracy = accuracy_score(y_test, partial_model.predict(X_test))

    # Offline diagnostic only: measure propagated labels against known train labels.
    propagation_label_accuracy = accuracy_score(
        y_train[partially_propagated_mask], y_partial
    )

    full_model = make_classifier()
    full_model.fit(X_train, y_train)
    full_accuracy = accuracy_score(y_test, full_model.predict(X_test))

    print("\n=== Semi-supervised experiments ===")
    print(f"Random 50 labeled samples           | accuracy={baseline_accuracy:.10f}")
    print(f"50 representative labeled samples   | accuracy={representative_accuracy:.10f}")
    print(f"All labels propagated               | accuracy={propagated_accuracy:.10f}")
    print(
        f"Partially propagated (closest 99%) | accuracy={partial_accuracy:.10f}"
    )
    print(f"Fully labeled training set          | accuracy={full_accuracy:.10f}")
    print(f"Representative samples labeled: {len(X_representative)}")
    print(f"Samples retained after filtering: {len(X_partial)} / {len(X_train)}")
    print(f"Propagated-label accuracy (offline): {propagation_label_accuracy:.10f}")

    # Plot representative handwritten digits and test accuracy comparison.
    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 1, height_ratios=[1.2, 1.0])

    image_grid = grid[0].subgridspec(5, 10, wspace=0.05, hspace=0.25)
    for idx, (image_vector, label) in enumerate(zip(X_representative, y_representative)):
        ax = fig.add_subplot(image_grid[idx // 10, idx % 10])
        ax.imshow(image_vector.reshape(8, 8), cmap="gray_r", interpolation="nearest")
        ax.set_title(str(int(label)), fontsize=9)
        ax.axis("off")
    fig.text(0.5, 0.98, "50 Representative Digit Images (simulated human labels)",
             ha="center", va="top", fontsize=14, weight="bold")

    ax = fig.add_subplot(grid[1])
    names = ["Random\n50 labels", "Representative\n50 labels", "All labels\npropagated",
             "Partial\npropagation", "Fully labeled\nreference"]
    scores = [baseline_accuracy, representative_accuracy, propagated_accuracy,
              partial_accuracy, full_accuracy]
    bars = ax.bar(names, scores)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Logistic Regression: Test Accuracy Comparison")
    ax.grid(axis="y", alpha=0.25)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, score + 0.012,
                f"{score:.3f}", ha="center", va="bottom", fontsize=9)

    plot_path = OUTPUT_DIR / "outputs" / "lesson_9_7_semi_supervised.png"
    fig.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved plot: {plot_path}")

    # Compile all data into JSON
    solutions = {
        "meta": {
            "dataset": "load_digits()",
            "split": "1400 train / 397 test (first 1400 shuffled)",
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": X_train.shape[1],
            "n_clusters": N_CLUSTERS,
            "n_labeled": N_LABELED,
            "percentile": PERCENTILE_CLOSEST,
        },
        "comparison": {
            "baseline_accuracy": float(baseline_accuracy),
            "representative_accuracy": float(representative_accuracy),
            "propagated_accuracy": float(propagated_accuracy),
            "partial_accuracy": float(partial_accuracy),
            "full_accuracy": float(full_accuracy),
        },
        "representative_images": {
            "images": X_representative.tolist(),
            "labels": y_representative.tolist(),
            "indices": representative_indices.tolist(),
        },
        "partial_propagation": {
            "n_retained": int(len(X_partial)),
            "n_total": int(len(X_train)),
            "retention_rate": float(len(X_partial) / len(X_train)),
            "propagation_label_accuracy": float(propagation_label_accuracy),
        },
        "terminal_output": {
            "dataset_info": f"Full X shape: {X_digits.shape}, Train: {X_train.shape}, Test: {X_test.shape}",
            "baseline": f"Random 50 labeled samples           | accuracy={baseline_accuracy:.10f}",
            "representative": f"50 representative labeled samples   | accuracy={representative_accuracy:.10f}",
            "propagated": f"All labels propagated               | accuracy={propagated_accuracy:.10f}",
            "partial": f"Partially propagated (closest 99%) | accuracy={partial_accuracy:.10f}",
            "full": f"Fully labeled training set          | accuracy={full_accuracy:.10f}",
            "summary": f"Representative samples labeled: {len(X_representative)}\nSamples retained after filtering: {len(X_partial)} / {len(X_train)}\nPropagated-label accuracy (offline): {propagation_label_accuracy:.10f}",
        },
    }

    # Save JSON
    json_path = OUTPUT_DIR / "lesson_9_7_solutions.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(solutions, f, indent=2, ensure_ascii=False)

    print(f"Saved: {json_path} ({json_path.stat().st_size} bytes)")
    print("\nDataset info:")
    print(f"  Train samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")
    print(f"  Features: {X_train.shape[1]}")
    print("\nSemi-supervised results:")
    print(f"  Baseline (random 50): {baseline_accuracy:.4f}")
    print(f"  Representative 50: {representative_accuracy:.4f}")
    print(f"  Propagated: {propagated_accuracy:.4f}")
    print(f"  Partial (99%): {partial_accuracy:.4f}")
    print(f"  Full reference: {full_accuracy:.4f}")


if __name__ == "__main__":
    main()