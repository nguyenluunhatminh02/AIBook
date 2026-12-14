"""Chapter 7 - Lesson 6: Extra-Trees (Extremely Randomized Trees)

Code-first lab based on the Extra-Trees section of
Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd ed.).

Experiments:
1. Compare RandomForestClassifier and ExtraTreesClassifier on make_moons.
2. Visualize their decision boundaries.
3. Inspect feature importances on the Iris dataset.

Run:
    pip install numpy matplotlib scikit-learn
    python lesson_7_6_extra_trees.py
"""

from __future__ import annotations

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris, make_moons
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def plot_decision_boundary(ax, model, X: np.ndarray, y: np.ndarray, title: str) -> None:
    """Plot a 2D classifier's decision regions and the data points."""
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    predictions = model.predict(grid).reshape(xx.shape)

    ax.contourf(xx, yy, predictions, alpha=0.25)
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", s=22)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")


def main() -> None:
    print("CHAPTER 7 — LESSON 6: EXTRA-TREES")
    print("=" * 58)

    # ------------------------------------------------------------------
    # Experiment 1: Compare Random Forest and Extra-Trees on make_moons
    # ------------------------------------------------------------------
    X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    print("\n1. DATASET")
    print(f"Full dataset : X={X.shape}, y={y.shape}")
    print(f"Training set : {X_train.shape[0]} samples")
    print(f"Test set     : {X_test.shape[0]} samples")

    # Use the same tree-count and leaf constraint for a fair, simple comparison.
    rf = RandomForestClassifier(
        n_estimators=300,
        max_leaf_nodes=16,
        n_jobs=-1,
        random_state=42,
    )
    extra = ExtraTreesClassifier(
        n_estimators=300,
        max_leaf_nodes=16,
        n_jobs=-1,
        random_state=42,
    )

    models = [("Random Forest", rf), ("Extra-Trees", extra)]
    results: list[tuple[str, float, float, float]] = []

    print("\n2. MODEL PERFORMANCE")
    print(f"{'Model':<18} {'Train acc.':>12} {'Test acc.':>11} {'Fit time (s)':>14}")
    print("-" * 59)

    for name, model in models:
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = perf_counter() - start
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        results.append((name, train_acc, test_acc, fit_seconds))
        print(f"{name:<18} {train_acc:>12.3f} {test_acc:>11.3f} {fit_seconds:>14.4f}")

    print("\nNote: fit time depends on CPU load and hardware; accuracy depends on this fixed split.")

    # ------------------------------------------------------------------
    # Experiment 2: Visualize decision boundaries
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_decision_boundary(axes[0], rf, X_test, y_test, "Random Forest")
    plot_decision_boundary(axes[1], extra, X_test, y_test, "Extra-Trees")
    fig.suptitle("Random Forest vs Extra-Trees — Decision Boundaries")
    fig.tight_layout()
    boundary_path = "lesson_7_6_extra_trees_boundaries.png"
    fig.savefig(boundary_path, dpi=160, bbox_inches="tight")
    print(f"\nSaved decision-boundary plot: {boundary_path}")

    # ------------------------------------------------------------------
    # Experiment 3: Feature importance on Iris (four original features)
    # ------------------------------------------------------------------
    iris = load_iris(as_frame=True)
    X_iris = iris.data
    y_iris = iris.target

    iris_forest = RandomForestClassifier(n_estimators=500, random_state=42, n_jobs=-1)
    iris_forest.fit(X_iris, y_iris)

    print("\n3. IRIS FEATURE IMPORTANCE (Random Forest)")
    print("=" * 58)
    importances = iris_forest.feature_importances_
    order = np.argsort(importances)[::-1]
    for idx in order:
        print(f"{importances[idx]:.3f}  {X_iris.columns[idx]}")

    fig2, ax = plt.subplots(figsize=(9, 5))
    ax.barh(X_iris.columns[order][::-1], importances[order][::-1])
    ax.set_xlabel("Feature importance")
    ax.set_title("Random Forest — Iris Feature Importance")
    fig2.tight_layout()
    importance_path = "lesson_7_6_iris_feature_importance.png"
    fig2.savefig(importance_path, dpi=160, bbox_inches="tight")
    print(f"Saved feature-importance plot: {importance_path}")

    print("\n4. QUICK INSPECTION")
    print(f"Random Forest trees : {len(rf.estimators_)}")
    print(f"Extra-Trees trees   : {len(extra.estimators_)}")
    print(f"Extra-Trees bootstrap: {extra.bootstrap}")
    print("Extra-Trees uses randomized split thresholds; bootstrap defaults to False.")

    plt.show()


if __name__ == "__main__":
    main()
