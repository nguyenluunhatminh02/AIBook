"""Chapter 6, Lesson 3: CART training algorithm (classification).

Code-first lab based on the Iris example in Hands-On Machine Learning,
3rd edition, Chapter 6.

This script implements the CART root-split search from scratch:
1. Try candidate thresholds for every feature.
2. Compute the weighted Gini impurity of the left/right subsets.
3. Select the feature + threshold with the smallest score.
4. Verify the root split against Scikit-Learn's DecisionTreeClassifier.

Dataset: Iris, built into Scikit-Learn (no CSV download required).
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier


def gini_impurity(y_subset: np.ndarray, n_classes: int) -> float:
    """Return Gini impurity for a 1D array of class labels."""
    if len(y_subset) == 0:
        return 0.0

    counts = np.bincount(y_subset, minlength=n_classes)
    probabilities = counts / counts.sum()
    return float(1.0 - np.sum(probabilities**2))


def weighted_gini(
    y_left: np.ndarray,
    y_right: np.ndarray,
    n_classes: int,
) -> float:
    """CART classification cost: size-weighted Gini of two child nodes."""
    total = len(y_left) + len(y_right)
    if total == 0:
        raise ValueError("Cannot evaluate a split with no samples.")

    left_weight = len(y_left) / total
    right_weight = len(y_right) / total

    return (
        left_weight * gini_impurity(y_left, n_classes)
        + right_weight * gini_impurity(y_right, n_classes)
    )


def candidate_thresholds(feature_values: np.ndarray) -> np.ndarray:
    """Generate midpoints between adjacent distinct sorted feature values."""
    unique_values = np.unique(feature_values)
    if len(unique_values) < 2:
        return np.array([], dtype=float)
    return (unique_values[:-1] + unique_values[1:]) / 2.0


def find_best_split(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_classes: int,
) -> tuple[int, float, float, list[dict[str, float | int | str]]]:
    """Search all features and candidate thresholds for the best root split."""
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("Expected X as 2D, y as 1D, with matching sample counts.")
    if X.shape[1] != len(feature_names):
        raise ValueError("feature_names length must match the number of columns in X.")

    results: list[dict[str, float | int | str]] = []
    best_feature = -1
    best_threshold = float("nan")
    best_cost = float("inf")

    for feature_idx, feature_name in enumerate(feature_names):
        values = X[:, feature_idx]

        for threshold in candidate_thresholds(values):
            left_mask = values <= threshold
            right_mask = ~left_mask

            y_left = y[left_mask]
            y_right = y[right_mask]

            cost = weighted_gini(y_left, y_right, n_classes)
            results.append(
                {
                    "feature_idx": feature_idx,
                    "feature": feature_name,
                    "threshold": float(threshold),
                    "weighted_gini": cost,
                    "left_samples": len(y_left),
                    "right_samples": len(y_right),
                }
            )

            if cost < best_cost:
                best_feature = feature_idx
                best_threshold = float(threshold)
                best_cost = cost

    if best_feature == -1:
        raise RuntimeError("No valid split was found.")

    return best_feature, best_threshold, best_cost, results


def print_class_counts(
    y_subset: np.ndarray,
    class_names: np.ndarray,
    n_classes: int,
) -> None:
    counts = np.bincount(y_subset, minlength=n_classes)
    summary = {str(class_names[i]): int(counts[i]) for i in range(n_classes)}
    print(summary)


def main() -> None:
    # 1. Load the same two Iris features used in the book's first tree example.
    iris = load_iris(as_frame=True)
    feature_names = ["petal length (cm)", "petal width (cm)"]
    X = iris.data[feature_names].to_numpy(dtype=float)
    y = iris.target.to_numpy(dtype=int)
    n_classes = len(iris.target_names)

    print("=" * 72)
    print("LESSON 6.3 — CART ROOT-SPLIT SEARCH")
    print("=" * 72)
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Classes: {list(iris.target_names)}")

    # 2. Calculate impurity before splitting (the root node).
    root_gini = gini_impurity(y, n_classes)
    print(f"\nRoot Gini before split: {root_gini:.6f}")
    print("Root class counts:")
    print_class_counts(y, iris.target_names, n_classes)

    # 3. Search every feature and candidate threshold.
    best_feature, best_threshold, best_cost, all_results = find_best_split(
        X, y, feature_names, n_classes
    )

    print("\nNumber of candidate splits evaluated:", len(all_results))
    print("\nBest split found by our CART implementation:")
    print(f"  Feature       : {feature_names[best_feature]}")
    print(f"  Threshold     : {best_threshold:.6f}")
    print(f"  Weighted Gini : {best_cost:.6f}")

    # 4. Inspect the resulting child nodes.
    left_mask = X[:, best_feature] <= best_threshold
    right_mask = ~left_mask
    y_left, y_right = y[left_mask], y[right_mask]

    print("\nLeft child (feature <= threshold):")
    print(f"  Samples: {len(y_left)}")
    print(f"  Gini   : {gini_impurity(y_left, n_classes):.6f}")
    print("  Counts :", end=" ")
    print_class_counts(y_left, iris.target_names, n_classes)

    print("\nRight child (feature > threshold):")
    print(f"  Samples: {len(y_right)}")
    print(f"  Gini   : {gini_impurity(y_right, n_classes):.6f}")
    print("  Counts :", end=" ")
    print_class_counts(y_right, iris.target_names, n_classes)

    # 5. Verify against Scikit-Learn using a tree limited to one split.
    sklearn_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=1,
        random_state=42,
    )
    sklearn_tree.fit(X, y)

    sklearn_feature_idx = int(sklearn_tree.tree_.feature[0])
    sklearn_threshold = float(sklearn_tree.tree_.threshold[0])
    sklearn_root_impurity = float(sklearn_tree.tree_.impurity[0])

    print("\nScikit-Learn verification:")
    print(f"  Root feature  : {feature_names[sklearn_feature_idx]}")
    print(f"  Threshold     : {sklearn_threshold:.6f}")
    print(f"  Root Gini     : {sklearn_root_impurity:.6f}")
    print("  Same feature? :", sklearn_feature_idx == best_feature)
    print(
        "  Same threshold? :",
        np.isclose(sklearn_threshold, best_threshold),
    )

    # 6. Show a few top-scoring candidate splits for inspection.
    print("\nTop 10 candidate splits (lowest weighted Gini first):")
    top_results = sorted(all_results, key=lambda item: float(item["weighted_gini"]))[:10]
    for rank, item in enumerate(top_results, start=1):
        print(
            f"{rank:2d}. {item['feature']:<22} "
            f"threshold={float(item['threshold']):.4f}  "
            f"weighted_gini={float(item['weighted_gini']):.6f}  "
            f"left={item['left_samples']:3d}  right={item['right_samples']:3d}"
        )

    print("\nDone. No external dataset download is required.")


if __name__ == "__main__":
    main()
