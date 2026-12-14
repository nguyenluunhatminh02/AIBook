"""Lesson 6.6 — Decision Tree limitations: axis orientation and high variance.

Code-first lab inspired by Chapter 6 of Hands-On Machine Learning (3rd ed.).
Experiments:
1) Train a Decision Tree on linearly separable data before/after a 45-degree rotation.
2) Apply StandardScaler + PCA before a depth-limited Decision Tree on Iris data.
3) Compare trees trained with different random seeds and feature subsampling.

Run:
    pip install numpy matplotlib scikit-learn
    python lesson_6_6_decision_tree_limitations.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


OUTPUT_DIR = Path(__file__).resolve().parent


def plot_decision_boundary(ax, model, X, y, title: str) -> None:
    """Plot a 2D classifier's decision regions and training samples."""
    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 350),
        np.linspace(y_min, y_max, 350),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.predict(grid).reshape(xx.shape)

    ax.contourf(xx, yy, zz, alpha=0.22, levels=np.arange(len(np.unique(y)) + 1) - 0.5)
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors="black", linewidths=0.35, s=22)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")


def experiment_axis_orientation() -> None:
    print("\n" + "=" * 72)
    print("EXPERIMENT 1 — SENSITIVITY TO AXIS ORIENTATION")
    print("=" * 72)

    # A linearly separable dataset whose original boundary is x1 = 0.
    # A single axis-aligned split classifies it perfectly before rotation.
    rng = np.random.RandomState(42)
    X = rng.uniform(-1.0, 1.0, size=(400, 2))
    y = (X[:, 0] > 0).astype(int)

    angle = np.deg2rad(45)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)],
         [np.sin(angle),  np.cos(angle)]]
    )
    X_rotated = X @ rotation

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    X_rotated_train = X_train @ rotation
    X_rotated_test = X_test @ rotation

    tree_original = DecisionTreeClassifier(random_state=42)
    tree_rotated = DecisionTreeClassifier(random_state=42)
    tree_original.fit(X_train, y_train)
    tree_rotated.fit(X_rotated_train, y_train)

    print(f"Original data  : train={tree_original.score(X_train, y_train):.3f}, "
          f"test={tree_original.score(X_test, y_test):.3f}, "
          f"depth={tree_original.get_depth()}, leaves={tree_original.get_n_leaves()}")
    print(f"Rotated data   : train={tree_rotated.score(X_rotated_train, y_train):.3f}, "
          f"test={tree_rotated.score(X_rotated_test, y_test):.3f}, "
          f"depth={tree_rotated.get_depth()}, leaves={tree_rotated.get_n_leaves()}")
    print("Interpretation: rotating the same linearly separable data typically makes the "
          "axis-aligned tree more complex; the test score shows whether that complexity "
          "hurts generalization on this particular sample.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_decision_boundary(
        axes[0], tree_original, X_train, y_train,
        f"Original orientation\ndepth={tree_original.get_depth()}, leaves={tree_original.get_n_leaves()}"
    )
    plot_decision_boundary(
        axes[1], tree_rotated, X_rotated_train, y_train,
        f"Rotated by 45°\ndepth={tree_rotated.get_depth()}, leaves={tree_rotated.get_n_leaves()}"
    )
    fig.suptitle("Decision Trees prefer axis-aligned (orthogonal) decision boundaries")
    fig.tight_layout()
    path = OUTPUT_DIR / "lesson_6_6_axis_orientation.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")


def experiment_pca_iris() -> None:
    print("\n" + "=" * 72)
    print("EXPERIMENT 2 — STANDARD SCALER + PCA + DECISION TREE (IRIS)")
    print("=" * 72)

    iris = load_iris(as_frame=True)
    X = iris.data[["petal length (cm)", "petal width (cm)"]].to_numpy()
    y = iris.target.to_numpy()

    # Baseline: a depth-2 tree in the original feature space.
    baseline = DecisionTreeClassifier(max_depth=2, random_state=42)
    baseline.fit(X, y)
    baseline_accuracy = baseline.score(X, y)

    # Following the book: scale the data, rotate using PCA, then fit a depth-2 tree.
    pca_pipeline = make_pipeline(StandardScaler(), PCA())
    X_pca = pca_pipeline.fit_transform(X)
    pca_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
    pca_tree.fit(X_pca, y)
    pca_accuracy = pca_tree.score(X_pca, y)

    print(f"Original features (2D): train accuracy={baseline_accuracy:.3f}, "
          f"depth={baseline.get_depth()}, leaves={baseline.get_n_leaves()}")
    print(f"Scaled + PCA features : train accuracy={pca_accuracy:.3f}, "
          f"depth={pca_tree.get_depth()}, leaves={pca_tree.get_n_leaves()}")
    print("Note: PCA often helps by rotating/decorrelating features, but it is not guaranteed "
          "to improve every dataset or every tree.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_decision_boundary(axes[0], baseline, X, y, "Original petal features (depth=2)")
    plot_decision_boundary(axes[1], pca_tree, X_pca, y, "StandardScaler + PCA (depth=2)")
    fig.suptitle("Iris: comparing a shallow tree before and after PCA")
    fig.tight_layout()
    path = OUTPUT_DIR / "lesson_6_6_iris_pca_comparison.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")


def baseline_depth(tree: DecisionTreeClassifier) -> int:
    return tree.get_depth()


def experiment_variance() -> None:
    print("\n" + "=" * 72)
    print("EXPERIMENT 3 — TREE VARIANCE / RANDOMNESS")
    print("=" * 72)

    X, y = make_moons(n_samples=500, noise=0.25, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    print("Same train/test split; max_features=1 makes the feature choice random at each node.")
    print(f"{'seed':>6} {'train_acc':>12} {'test_acc':>11} {'depth':>8} {'leaves':>8}")
    models = []
    for seed in (0, 1, 2, 3, 4):
        model = DecisionTreeClassifier(
            max_features=1,
            random_state=seed,
        )
        model.fit(X_train, y_train)
        print(
            f"{seed:>6} "
            f"{model.score(X_train, y_train):>12.3f} "
            f"{model.score(X_test, y_test):>11.3f} "
            f"{model.get_depth():>8} "
            f"{model.get_n_leaves():>8}"
        )
        if seed in (0, 1, 2):
            models.append((seed, model))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (seed, model) in zip(axes, models):
        plot_decision_boundary(
            ax, model, X_train, y_train,
            f"random_state={seed}\ndepth={model.get_depth()}, leaves={model.get_n_leaves()}"
        )
    fig.suptitle("Different random seeds can grow different Decision Trees")
    fig.tight_layout()
    path = OUTPUT_DIR / "lesson_6_6_tree_variance.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {path}")
    print("Interpretation: changing the random seed can change the learned tree and its "
          "metrics. This illustrates variance; results depend on data and configuration.")


def main() -> None:
    experiment_axis_orientation()
    experiment_pca_iris()
    experiment_variance()
    print("\nDone. Open the generated PNG files to inspect the decision boundaries.")


if __name__ == "__main__":
    main()
