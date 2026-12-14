"""Chapter 7 - Lesson 5: Random Forests

Code-first lab based on Hands-On Machine Learning, 3rd Edition.
Dataset: make_moons (500 samples, noise=0.30, random_state=42).

Experiments:
1. Train a single Decision Tree baseline.
2. Train a RandomForestClassifier.
3. Build an equivalent BaggingClassifier + DecisionTreeClassifier setup.
4. Compare test accuracy and inspect the forest's trees.
5. Run a small n_estimators experiment.

No external dataset download is required.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import sklearn
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    print("=" * 72)
    print("CHAPTER 7 — LESSON 5: RANDOM FORESTS")
    print("=" * 72)
    print(f"Python: {sys.version.split()[0]}")
    print(f"scikit-learn: {sklearn.__version__}")

    # 1. Generate the same kind of dataset used in the chapter's voting example.
    X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    print("\n1. DATASET")
    print(f"Full dataset : X={X.shape}, y={y.shape}")
    print(f"Training set: X={X_train.shape}, y={y_train.shape}")
    print(f"Test set    : X={X_test.shape}, y={y_test.shape}")

    # 2. Train a single tree as a baseline.
    single_tree = DecisionTreeClassifier(random_state=42)
    single_tree.fit(X_train, y_train)

    # 3. Train a Random Forest using the chapter's core configuration.
    # Each tree considers a random subset of features at each split.
    forest = RandomForestClassifier(
        n_estimators=500,
        max_leaf_nodes=16,
        n_jobs=-1,
        random_state=42,
    )
    forest.fit(X_train, y_train)

    # 4. Demonstrate the conceptual equivalence described in the book:
    # RandomForestClassifier is closely represented by bagging Decision Trees
    # that use max_features="sqrt" at each split.
    bagging_as_forest = BaggingClassifier(
        estimator=DecisionTreeClassifier(
            max_features="sqrt",
            max_leaf_nodes=16,
            random_state=42,
        ),
        n_estimators=500,
        n_jobs=-1,
        random_state=42,
    )
    bagging_as_forest.fit(X_train, y_train)

    # 5. Evaluate models on the same held-out test set.
    models = [
        ("Single Decision Tree", single_tree),
        ("Random Forest", forest),
        ("Bagging + randomized-feature Tree", bagging_as_forest),
    ]

    print("\n2. MODEL PERFORMANCE")
    print(f"{'Model':38s} {'Train acc.':>11s} {'Test acc.':>10s}")
    print("-" * 62)
    for name, model in models:
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        print(f"{name:38s} {train_acc:11.3f} {test_acc:10.3f}")

    # 6. Inspect forest structure.
    print("\n3. RANDOM FOREST STRUCTURE")
    print(f"Number of trees: {len(forest.estimators_)}")
    print(f"Max leaf nodes per tree (configured): {forest.max_leaf_nodes}")
    print(f"Features per split (default for classifier): {forest.max_features}")
    print("First 5 tree depths:", [tree.get_depth() for tree in forest.estimators_[:5]])
    print("First 5 tree leaf counts:", [tree.get_n_leaves() for tree in forest.estimators_[:5]])

    # 7. Inspect individual tree predictions versus the forest prediction.
    sample = X_test[:5]
    tree_votes = np.array([tree.predict(sample) for tree in forest.estimators_[:5]])
    forest_predictions = forest.predict(sample)

    print("\n4. FIRST FIVE TEST-SAMPLE PREDICTIONS")
    for i, (features, prediction) in enumerate(zip(sample, forest_predictions)):
        votes = tree_votes[:, i].astype(int).tolist()
        print(
            f"Sample {i}: features={np.round(features, 3).tolist()}, "
            f"first_5_tree_votes={votes}, forest_prediction={int(prediction)}"
        )

    # 8. Probability estimates from the forest.
    print("\n5. PREDICTED CLASS PROBABILITIES")
    probabilities = forest.predict_proba(sample)
    for i, row in enumerate(probabilities):
        print(f"Sample {i}: {np.round(row, 3).tolist()} -> class {int(forest_predictions[i])}")

    # 9. Show a compact experiment with the number of trees.
    print("\n6. N_ESTIMATORS EXPERIMENT")
    print(f"{'n_estimators':>13s} {'Test accuracy':>15s}")
    print("-" * 30)
    for n_estimators in [10, 50, 100, 300, 500]:
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_leaf_nodes=16,
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        print(f"{n_estimators:13d} {score:15.3f}")

    print("\n7. CLASSIFICATION REPORT — RANDOM FOREST")
    print(classification_report(y_test, forest.predict(X_test), digits=3))

    # 10. Plot decision boundaries for a single tree vs. the Random Forest.
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 350),
        np.linspace(y_min, y_max, 350),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, model, title in [
        (axes[0], single_tree, "Single Decision Tree"),
        (axes[1], forest, "Random Forest (500 trees)"),
    ]:
        regions = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, regions, alpha=0.25)
        ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, s=16, edgecolors="none")
        ax.set_title(title)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
    fig.suptitle("Decision boundaries: single tree vs. random forest")
    output_path = "lesson_7_5_random_forest_boundaries.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"\nDecision-boundary plot saved to: {output_path}")

    print("Notes:")
    print("- Random Forest adds feature randomness when growing each Decision Tree.")
    print("- Each split considers a random subset of features; the classifier default is sqrt(n_features).")
    print("- Predictions are aggregated across trees (majority class for classification).")
    print("- Scores may vary across scikit-learn versions; random_state makes this run reproducible.")


if __name__ == "__main__":
    warnings.filterwarnings("default")
    main()
