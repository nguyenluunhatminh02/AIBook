"""Chapter 6, Lesson 2: Gini Impurity and Entropy.

Code-first exercise based on the Iris Decision Tree example in
Hands-On Machine Learning, 3rd edition, Chapter 6.

Run:
    pip install scikit-learn numpy matplotlib
    python lesson_6_2_gini_entropy.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree


def gini_impurity(class_counts: list[int] | np.ndarray) -> float:
    """Compute Gini impurity from counts for each class."""
    counts = np.asarray(class_counts, dtype=float)
    total = counts.sum()
    if counts.ndim != 1 or total <= 0:
        raise ValueError("class_counts must be a non-empty 1D array with a positive sum")
    probabilities = counts / total
    return float(1.0 - np.sum(probabilities**2))


def entropy(class_counts: list[int] | np.ndarray) -> float:
    """Compute Shannon entropy (base 2) from counts for each class."""
    counts = np.asarray(class_counts, dtype=float)
    total = counts.sum()
    if counts.ndim != 1 or total <= 0:
        raise ValueError("class_counts must be a non-empty 1D array with a positive sum")
    probabilities = counts / total
    probabilities = probabilities[probabilities > 0]  # avoid log2(0)
    value = -np.sum(probabilities * np.log2(probabilities))
    return float(0.0 if np.isclose(value, 0.0) else value)


def main() -> None:
    # Part 1: calculate impurity for the nodes shown in Figure 6-1.
    # Class order: [setosa, versicolor, virginica].
    nodes = {
        "Root": [50, 50, 50],
        "Setosa leaf": [50, 0, 0],
        "Versicolor leaf": [0, 49, 5],
        "Virginica leaf": [0, 1, 45],
    }

    print("=== Part 1: Manual Gini and Entropy calculations ===")
    for node_name, counts in nodes.items():
        print(
            f"{node_name:18s} counts={counts} "
            f"Gini={gini_impurity(counts):.3f} "
            f"Entropy={entropy(counts):.3f}"
        )

    # Part 2: train the same shallow Iris tree used in the chapter.
    iris = load_iris(as_frame=True)
    X = iris.data[["petal length (cm)", "petal width (cm)"]]
    y = iris.target

    gini_tree = DecisionTreeClassifier(
        criterion="gini", max_depth=2, random_state=42
    )
    gini_tree.fit(X, y)

    print("\n=== Part 2: Scikit-Learn Gini tree ===")
    print("Criterion:", gini_tree.criterion)
    print("Node impurity:", np.round(gini_tree.tree_.impurity, 3))

    # Part 3: fit another tree using entropy as the splitting criterion.
    entropy_tree = DecisionTreeClassifier(
        criterion="entropy", max_depth=2, random_state=42
    )
    entropy_tree.fit(X, y)

    print("\n=== Part 3: Scikit-Learn Entropy tree ===")
    print("Criterion:", entropy_tree.criterion)
    print("Node impurity:", np.round(entropy_tree.tree_.impurity, 3))
    print("Gini-tree training accuracy:", round(gini_tree.score(X, y), 3))
    print("Entropy-tree training accuracy:", round(entropy_tree.score(X, y), 3))

    # Part 4: visualize both trees side by side.
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))

    plot_tree(
        gini_tree,
        feature_names=list(X.columns),
        class_names=list(iris.target_names),
        filled=True,
        rounded=True,
        ax=axes[0],
    )
    axes[0].set_title("Decision Tree — Gini")

    plot_tree(
        entropy_tree,
        feature_names=list(X.columns),
        class_names=list(iris.target_names),
        filled=True,
        rounded=True,
        ax=axes[1],
    )
    axes[1].set_title("Decision Tree — Entropy")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
