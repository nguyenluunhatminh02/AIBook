"""Chapter 7 - Lesson 4: Random Patches and Random Subspaces

Code-first lab based on Hands-On Machine Learning, 3rd Edition.

Experiments:
1. A single Decision Tree baseline.
2. Bagging instances only.
3. Random Patches: sample training instances and features.
4. Random Subspaces: keep all training instances, sample features.

Dataset is generated locally with scikit-learn; no download is required.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def evaluate(name: str, model, X_test: np.ndarray, y_test: np.ndarray) -> float:
    """Print and return test accuracy for a fitted classifier."""
    predictions = model.predict(X_test)
    score = accuracy_score(y_test, predictions)
    print(f"{name:<27} {score:.3f}")
    return score


def inspect_first_estimator(name: str, model, n_train: int) -> None:
    """Show how many rows and columns the first base estimator received."""
    sample_indices = model.estimators_samples_[0]
    feature_indices = model.estimators_features_[0]

    print(f"\n{name} — first base estimator")
    print(f"  Rows drawn       : {len(sample_indices)}")
    print(f"  Unique rows      : {len(np.unique(sample_indices))}/{n_train}")
    print(f"  Features selected: {len(feature_indices)}")
    print(f"  Feature indices  : {feature_indices.tolist()}")
    print(f"  Row indices      : {sample_indices[:15].tolist()} ...")


def main() -> None:
    print("CHAPTER 7 — LESSON 4: RANDOM PATCHES AND RANDOM SUBSPACES")
    print("=" * 65)

    # 1. Create a reproducible dataset. There are 10 input features.
    X, y = make_classification(
        n_samples=1_000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        class_sep=1.0,
        flip_y=0.03,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )

    n_train, n_features = X_train.shape
    print(f"\nDataset shape : X={X.shape}, y={y.shape}")
    print(f"Training set  : {X_train.shape}")
    print(f"Test set      : {X_test.shape}")
    print(f"Total features: {n_features}")

    # 2. Baseline: one Decision Tree trained on all training rows/features.
    single_tree = DecisionTreeClassifier(random_state=42)
    single_tree.fit(X_train, y_train)

    # 3. Bagging instances only: bootstrap rows, use all features.
    bagging_instances = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=200,
        max_samples=0.8,
        max_features=1.0,
        bootstrap=True,
        bootstrap_features=False,
        n_jobs=-1,
        random_state=42,
    )
    bagging_instances.fit(X_train, y_train)

    # 4. Random Patches: sample both rows and columns.
    #    Rows: bootstrap=True, max_samples=0.8.
    #    Features: max_features=0.7, without feature replacement.
    random_patches = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=200,
        max_samples=0.8,
        max_features=0.7,
        bootstrap=True,
        bootstrap_features=False,
        n_jobs=-1,
        random_state=42,
    )
    random_patches.fit(X_train, y_train)

    # 5. Random Subspaces: keep all rows, sample only columns.
    #    bootstrap=False + max_samples=1.0 keeps every training row.
    #    max_features=0.7 selects a feature subset for each estimator.
    random_subspaces = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=200,
        max_samples=1.0,
        max_features=0.7,
        bootstrap=False,
        bootstrap_features=False,
        n_jobs=-1,
        random_state=42,
    )
    random_subspaces.fit(X_train, y_train)

    # 6. Evaluate all models on the same held-out test set.
    print("\nTEST ACCURACY")
    print("-" * 43)
    scores = {}
    scores["Single Decision Tree"] = evaluate(
        "Single Decision Tree", single_tree, X_test, y_test
    )
    scores["Bagging (rows only)"] = evaluate(
        "Bagging (rows only)", bagging_instances, X_test, y_test
    )
    scores["Random Patches"] = evaluate(
        "Random Patches", random_patches, X_test, y_test
    )
    scores["Random Subspaces"] = evaluate(
        "Random Subspaces", random_subspaces, X_test, y_test
    )

    # 7. Inspect how samples/features are selected for one estimator.
    inspect_first_estimator("Bagging (rows only)", bagging_instances, n_train)
    inspect_first_estimator("Random Patches", random_patches, n_train)
    inspect_first_estimator("Random Subspaces", random_subspaces, n_train)

    # 8. Display selected feature counts across the ensemble.
    print("\nFEATURE COUNT PER BASE ESTIMATOR")
    for name, model in [
        ("Bagging (rows only)", bagging_instances),
        ("Random Patches", random_patches),
        ("Random Subspaces", random_subspaces),
    ]:
        counts = [len(indices) for indices in model.estimators_features_]
        print(
            f"{name:<27} min={min(counts):2d}, "
            f"max={max(counts):2d}, mean={np.mean(counts):.1f}"
        )

    # 9. Summarize best test score (this is descriptive, not model selection).
    best_name = max(scores, key=scores.get)
    print("\nBest score in this one split:", best_name, f"({scores[best_name]:.3f})")
    print("Note: rankings can change with another dataset or split; compare with CV in real work.")


if __name__ == "__main__":
    main()
