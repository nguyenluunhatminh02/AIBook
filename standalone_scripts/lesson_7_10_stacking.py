"""Chapter 7 - Lesson 10: Stacking (Stacked Generalization)

Runnable lab based on Hands-On Machine Learning, 3rd Edition, Chapter 7.
Demonstrates out-of-fold (OOF) predictions, a manually trained blender,
and scikit-learn's StackingClassifier on the two-moons dataset.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import make_moons
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.svm import SVC
from sklearn.base import clone


OUTPUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42


def make_base_estimators():
    """Return fresh, unfitted base estimators."""
    return [
        ("lr", LogisticRegression(random_state=RANDOM_STATE, max_iter=2_000)),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE)),
        ("svc", SVC(probability=True, random_state=RANDOM_STATE)),
    ]


def plot_decision_boundary(ax, model, X, y, title: str) -> None:
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 240),
        np.linspace(y_min, y_max, 240),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = model.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, zz, alpha=0.22)
    ax.scatter(X[:, 0], X[:, 1], c=y, s=16, edgecolor="k", linewidth=0.25)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")


def main() -> None:
    print(f"Python lab | scikit-learn {sklearn.__version__}")
    print("Dataset: make_moons(n_samples=500, noise=0.30, random_state=42)")

    X, y = make_moons(n_samples=500, noise=0.30, random_state=RANDOM_STATE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=RANDOM_STATE
    )
    print(f"Full dataset: {X.shape}; train: {X_train.shape}; test: {X_test.shape}")

    estimators = make_base_estimators()
    fitted_base_models = {}
    scores: list[tuple[str, float, float]] = []

    # Fit and evaluate individual classifiers.
    for name, estimator in estimators:
        model = clone(estimator)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        pred = model.predict(X_test)
        scores.append((name.upper(), accuracy_score(y_test, pred), fit_seconds))
        fitted_base_models[name] = model

    # Soft voting baseline.
    voting = VotingClassifier(
        estimators=make_base_estimators(),
        voting="soft",
        n_jobs=-1,
    )
    start = time.perf_counter()
    voting.fit(X_train, y_train)
    voting_seconds = time.perf_counter() - start
    voting_pred = voting.predict(X_test)
    voting_acc = accuracy_score(y_test, voting_pred)
    scores.append(("Soft Voting", voting_acc, voting_seconds))

    # Manual stacking: build one OOF positive-class probability per base model.
    # Every row's OOF feature is produced by a model that did not train on that row.
    oof_columns = []
    for name, estimator in make_base_estimators():
        oof_proba = cross_val_predict(
            clone(estimator),
            X_train,
            y_train,
            cv=5,
            method="predict_proba",
            n_jobs=-1,
        )
        oof_columns.append(oof_proba[:, 1])
    X_meta_train = np.column_stack(oof_columns)

    # Train the blender only on OOF predictions, not in-sample predictions.
    blender = LogisticRegression(random_state=RANDOM_STATE, max_iter=2_000)
    blender.fit(X_meta_train, y_train)

    # Refit base learners on the entire training set, then generate meta-features
    # for the previously untouched test set.
    X_meta_test = np.column_stack([
        fitted_base_models[name].predict_proba(X_test)[:, 1]
        for name, _ in make_base_estimators()
    ])
    manual_stack_pred = blender.predict(X_meta_test)
    manual_stack_acc = accuracy_score(y_test, manual_stack_pred)
    scores.append(("Manual Stacking", manual_stack_acc, float("nan")))

    # Scikit-learn implementation, following the book's model choices.
    stack = StackingClassifier(
        estimators=make_base_estimators(),
        final_estimator=RandomForestClassifier(random_state=RANDOM_STATE + 1),
        cv=5,
        n_jobs=-1,
    )
    start = time.perf_counter()
    stack.fit(X_train, y_train)
    stack_seconds = time.perf_counter() - start
    stack_pred = stack.predict(X_test)
    stack_acc = accuracy_score(y_test, stack_pred)
    scores.append(("StackingClassifier", stack_acc, stack_seconds))

    print("\nOOF meta-feature matrix")
    print(f"Shape: {X_meta_train.shape} (training samples x base predictors)")
    print("Columns: LR positive probability, RF positive probability, SVC positive probability")

    print("\nAccuracy comparison")
    print(f"{'Model':<23} {'Test accuracy':>14} {'Fit time (s)':>14}")
    print("-" * 54)
    for name, accuracy, fit_seconds in scores:
        fit_text = f"{fit_seconds:.4f}" if np.isfinite(fit_seconds) else "manual steps"
        print(f"{name:<23} {accuracy:>13.3%} {fit_text:>14}")

    # Plot decision boundaries for soft voting and stacking.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    plot_decision_boundary(axes[0], voting, X_test, y_test, f"Soft Voting | Test acc={voting_acc:.3f}")
    plot_decision_boundary(axes[1], stack, X_test, y_test, f"StackingClassifier | Test acc={stack_acc:.3f}")
    boundary_path = OUTPUT_DIR / "lesson_7_10_stacking_boundaries.png"
    fig.savefig(boundary_path, dpi=160)
    plt.close(fig)

    # Plot test accuracy comparison.
    chart_names = [row[0] for row in scores]
    chart_values = [row[1] for row in scores]
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    bars = ax.bar(chart_names, chart_values)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Individual classifiers vs voting vs stacking")
    ax.tick_params(axis="x", rotation=18)
    ax.bar_label(bars, fmt="%.3f", padding=3)
    accuracy_path = OUTPUT_DIR / "lesson_7_10_stacking_accuracy.png"
    fig.savefig(accuracy_path, dpi=160)
    plt.close(fig)

    print("\nSaved plots:")
    print(f"- {boundary_path}")
    print(f"- {accuracy_path}")
    print("\nNote: scores depend on the data split and library version; compare models on the same split.")


if __name__ == "__main__":
    main()
