"""Chapter 6 - Lesson 4: Decision Tree Regularization and Overfitting.

Reproduces the main moons-dataset experiment from Hands-On Machine Learning,
3rd edition, Chapter 6, then adds a small hyperparameter comparison.

Run:
    pip install numpy matplotlib scikit-learn
    python lesson_6_4_decision_tree_regularization.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier


def plot_decision_boundary(ax, model, X, y, title: str) -> None:
    """Draw a 2D decision surface and training samples."""
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 350),
        np.linspace(y_min, y_max, 350),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    predictions = model.predict(grid).reshape(xx.shape)

    ax.contourf(xx, yy, predictions, alpha=0.25, cmap="coolwarm")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="black", s=30)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.grid(alpha=0.2)


def main() -> None:
    # 1. Create the training dataset (same parameters as the book).
    X_train, y_train = make_moons(
        n_samples=150,
        noise=0.2,
        random_state=42,
    )

    # 2. Train an unconstrained tree and a regularized tree.
    tree_unregularized = DecisionTreeClassifier(random_state=42)
    tree_regularized = DecisionTreeClassifier(
        min_samples_leaf=5,
        random_state=42,
    )

    tree_unregularized.fit(X_train, y_train)
    tree_regularized.fit(X_train, y_train)

    # 3. Create a separate test set using a different random seed (same as book).
    X_test, y_test = make_moons(
        n_samples=1_000,
        noise=0.2,
        random_state=43,
    )

    # 4. Report train/test performance and tree complexity.
    models = {
        "Unregularized": tree_unregularized,
        "min_samples_leaf=5": tree_regularized,
    }

    print("=" * 72)
    print("LESSON 6.4 — DECISION TREE REGULARIZATION")
    print("=" * 72)
    print(f"Training set: X={X_train.shape}, y={y_train.shape}")
    print(f"Test set:     X={X_test.shape}, y={y_test.shape}")
    print()
    print(f"{'Model':<24}{'Train acc.':>12}{'Test acc.':>12}{'Depth':>10}{'Leaves':>10}")
    print("-" * 68)

    for name, model in models.items():
        print(
            f"{name:<24}"
            f"{model.score(X_train, y_train):>12.3f}"
            f"{model.score(X_test, y_test):>12.3f}"
            f"{model.get_depth():>10}"
            f"{model.get_n_leaves():>10}"
        )

    print("\nBook reference test accuracy (same dataset settings):")
    print("  Unregularized tree:      0.898")
    print("  min_samples_leaf=5 tree: 0.920")
    print("Your local values may vary slightly with library versions.")

    # 5. Plot the decision boundaries (like Figure 6-3 in the book).
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_decision_boundary(
        axes[0], tree_unregularized, X_train, y_train,
        "Unregularized Decision Tree",
    )
    plot_decision_boundary(
        axes[1], tree_regularized, X_train, y_train,
        "Regularized: min_samples_leaf=5",
    )
    fig.suptitle("Decision boundaries: overfitting vs. regularization", fontsize=14)
    fig.tight_layout()
    image_path = Path(__file__).with_name("lesson_6_4_decision_boundaries.png")
    fig.savefig(image_path, dpi=160, bbox_inches="tight")
    print(f"\nDecision-boundary plot saved to: {image_path}")
    plt.show()

    # 6. Compare a few regularization settings on the same train/test split.
    experiment_configs = [
        ("No constraints", {}),
        ("max_depth=2", {"max_depth": 2}),
        ("max_depth=4", {"max_depth": 4}),
        ("min_samples_split=10", {"min_samples_split": 10}),
        ("min_samples_leaf=5", {"min_samples_leaf": 5}),
        ("min_samples_leaf=10", {"min_samples_leaf": 10}),
        ("max_leaf_nodes=8", {"max_leaf_nodes": 8}),
    ]

    print("\nHYPERPARAMETER EXPERIMENT")
    print(f"{'Configuration':<25}{'Train acc.':>12}{'Test acc.':>12}{'Depth':>10}{'Leaves':>10}")
    print("-" * 69)

    results = []
    for label, params in experiment_configs:
        candidate = DecisionTreeClassifier(random_state=42, **params)
        candidate.fit(X_train, y_train)
        train_acc = candidate.score(X_train, y_train)
        test_acc = candidate.score(X_test, y_test)
        results.append((label, train_acc, test_acc, candidate.get_depth(), candidate.get_n_leaves()))
        print(
            f"{label:<25}{train_acc:>12.3f}{test_acc:>12.3f}"
            f"{candidate.get_depth():>10}{candidate.get_n_leaves():>10}"
        )

    print("\nREAD THE RESULTS")
    print("- A very high training score with a lower test score suggests overfitting.")
    print("- Regularization restricts tree complexity; it can improve generalization.")
    print("- Too much regularization can cause underfitting, so compare both scores.")


if __name__ == "__main__":
    main()
