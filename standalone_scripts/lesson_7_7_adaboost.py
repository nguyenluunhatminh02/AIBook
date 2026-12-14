"""Chapter 7, Lesson 7: AdaBoost (Adaptive Boosting)

Run:
    python lesson_7_7_adaboost.py

Dependencies:
    pip install numpy matplotlib scikit-learn

The lab uses the two-moons dataset and follows the AdaBoostClassifier example
from Hands-On Machine Learning (3rd Edition): 30 decision stumps and
learning_rate=0.5.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
N_ESTIMATORS = 30
LEARNING_RATE = 0.5
OUTPUT_DIR = Path(__file__).resolve().parent


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def make_dataset() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    X, y = make_moons(n_samples=500, noise=0.30, random_state=RANDOM_STATE)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE + 1,
        stratify=y_temp,
    )
    return X_train, X_valid, X_test, y_train, y_valid, y_test


def explain_first_weight_update(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> None:
    """Manually demonstrate the first binary AdaBoost weight update."""
    print_section("1. First AdaBoost iteration: sample-weight update")

    n_samples = len(y_train)
    sample_weights = np.full(n_samples, 1.0 / n_samples)

    first_stump = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
    first_stump.fit(X_train, y_train, sample_weight=sample_weights)
    predictions = first_stump.predict(X_train)
    misclassified = predictions != y_train

    weighted_error = float(np.sum(sample_weights[misclassified]))
    if not 0.0 < weighted_error < 0.5:
        raise RuntimeError(
            "The first stump did not produce an error in (0, 0.5); "
            "the hand-worked binary AdaBoost update cannot be shown."
        )

    alpha = LEARNING_RATE * np.log((1.0 - weighted_error) / weighted_error)
    updated_weights = sample_weights.copy()
    updated_weights[misclassified] *= np.exp(alpha)
    updated_weights /= updated_weights.sum()

    print(f"Training samples             : {n_samples}")
    print(f"Initial weight per sample    : {sample_weights[0]:.6f}")
    print(f"Weighted error of first stump: {weighted_error:.4f}")
    print(f"Learner weight (alpha)       : {alpha:.4f}")
    print(f"Sum of updated weights       : {updated_weights.sum():.6f}")
    correct_indices = np.flatnonzero(~misclassified)[:5]
    wrong_indices = np.flatnonzero(misclassified)[:5]
    selected_indices = np.concatenate([correct_indices, wrong_indices])
    print("\nFive correctly classified + five misclassified samples:")
    print("idx | true | predicted | wrong? | weight before | weight after")
    for idx in selected_indices:
        print(
            f"{idx:>3} | {y_train[idx]:>4} | {predictions[idx]:>9} | "
            f"{str(bool(misclassified[idx])):>6} | "
            f"{sample_weights[idx]:>13.6f} | {updated_weights[idx]:>12.6f}"
        )

    print(
        "\nNotice: correctly classified samples keep their relative weight; "
        "misclassified samples receive a larger weight before normalization."
    )


def plot_decision_boundaries(
    X_train: np.ndarray,
    y_train: np.ndarray,
    stump: DecisionTreeClassifier,
    ada: AdaBoostClassifier,
) -> Path:
    x_min, x_max = X_train[:, 0].min() - 0.6, X_train[:, 0].max() + 0.6
    y_min, y_max = X_train[:, 1].min() - 0.6, X_train[:, 1].max() + 0.6
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 350),
        np.linspace(y_min, y_max, 350),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    models = [
        (stump, "One Decision Stump"),
        (ada, f"AdaBoost: {N_ESTIMATORS} Stumps"),
    ]

    for ax, (model, title) in zip(axes, models):
        zz = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, alpha=0.22, levels=[-0.5, 0.5, 1.5])
        ax.scatter(
            X_train[:, 0],
            X_train[:, 1],
            c=y_train,
            cmap="coolwarm",
            edgecolors="k",
            linewidths=0.35,
            s=24,
        )
        ax.set_title(title)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.18)

    path = OUTPUT_DIR / "lesson_7_7_adaboost_boundaries.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_staged_accuracy(
    ada: AdaBoostClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
) -> tuple[Path, list[float], list[float]]:
    train_scores = [accuracy_score(y_train, pred) for pred in ada.staged_predict(X_train)]
    valid_scores = [accuracy_score(y_valid, pred) for pred in ada.staged_predict(X_valid)]
    rounds = np.arange(1, len(train_scores) + 1)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(rounds, train_scores, marker="o", markersize=3, label="Train accuracy")
    ax.plot(rounds, valid_scores, marker="o", markersize=3, label="Validation accuracy")
    ax.set_title("AdaBoost accuracy by boosting round")
    ax.set_xlabel("Number of estimators")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.45, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()

    path = OUTPUT_DIR / "lesson_7_7_adaboost_staged_accuracy.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path, train_scores, valid_scores


def main() -> None:
    print("Hands-On Machine Learning — Chapter 7, Lesson 7: AdaBoost")
    print(f"scikit-learn version: {sklearn.__version__}")

    X_train, X_valid, X_test, y_train, y_valid, y_test = make_dataset()
    print(
        f"\nDataset: train={X_train.shape}, validation={X_valid.shape}, "
        f"test={X_test.shape}"
    )

    explain_first_weight_update(X_train, y_train)

    print_section("2. Train one weak learner and the AdaBoost ensemble")
    stump = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
    start = time.perf_counter()
    stump.fit(X_train, y_train)
    stump_fit_time = time.perf_counter() - start

    # The book's AdaBoost example: 30 decision stumps, learning_rate=0.5.
    ada = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=N_ESTIMATORS,
        learning_rate=LEARNING_RATE,
        random_state=RANDOM_STATE,
    )
    start = time.perf_counter()
    ada.fit(X_train, y_train)
    ada_fit_time = time.perf_counter() - start

    models = [("One stump", stump), ("AdaBoost", ada)]
    print(
        f"{'Model':<16} {'Train acc.':>11} {'Valid acc.':>11} "
        f"{'Test acc.':>10} {'Fit time (s)':>14}"
    )
    print("-" * 68)
    for name, model in models:
        train_acc = accuracy_score(y_train, model.predict(X_train))
        valid_acc = accuracy_score(y_valid, model.predict(X_valid))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        fit_time = stump_fit_time if name == "One stump" else ada_fit_time
        print(
            f"{name:<16} {train_acc:>11.3f} {valid_acc:>11.3f} "
            f"{test_acc:>10.3f} {fit_time:>14.4f}"
        )

    print_section("3. Inspect the learned ensemble")
    print(f"Requested estimators : {N_ESTIMATORS}")
    print(f"Fitted estimators    : {len(ada.estimators_)}")
    print(f"Learning rate        : {LEARNING_RATE}")
    print("First 5 estimator errors :", np.round(ada.estimator_errors_[:5], 4))
    print("First 5 estimator weights:", np.round(ada.estimator_weights_[:5], 4))
    print(
        "\nThe estimator weight controls how strongly that weak learner's vote "
        "contributes to the final prediction."
    )

    boundary_path = plot_decision_boundaries(X_train, y_train, stump, ada)
    staged_path, train_scores, valid_scores = plot_staged_accuracy(
        ada, X_train, y_train, X_valid, y_valid
    )

    print_section("4. Accuracy as boosting adds more estimators")
    print(f"First round — train: {train_scores[0]:.3f}, validation: {valid_scores[0]:.3f}")
    print(f"Last round  — train: {train_scores[-1]:.3f}, validation: {valid_scores[-1]:.3f}")
    best_round = int(np.argmax(valid_scores)) + 1
    print(
        f"Best validation accuracy in this run: {max(valid_scores):.3f} "
        f"at {best_round} estimator(s)."
    )
    print("Use validation/CV for model selection; keep the test set for final evaluation.")

    print_section("5. Saved plots")
    print(boundary_path)
    print(staged_path)
    print("\nDone.")


if __name__ == "__main__":
    main()
