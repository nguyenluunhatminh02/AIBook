"""Chapter 7 - Lesson 1: Voting Classifiers

Code-first lab based on the Voting Classifiers example in
Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (3rd ed.).

Dataset: make_moons(n_samples=500, noise=0.30, random_state=42)
Models: Logistic Regression, Random Forest, SVC
Experiments: individual models, hard voting, soft voting
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def build_estimators(*, svc_probability: bool = False):
    """Return fresh estimators so each VotingClassifier can clone and fit them."""
    return [
        ("lr", LogisticRegression(random_state=42)),
        ("rf", RandomForestClassifier(random_state=42)),
        ("svc", SVC(probability=svc_probability, random_state=42)),
    ]


def plot_decision_boundary(ax, estimator, X, y, title: str) -> None:
    """Plot a 2D classifier's decision regions and training points."""
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 250),
        np.linspace(y_min, y_max, 250),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    predictions = estimator.predict(grid).reshape(xx.shape)

    ax.contourf(xx, yy, predictions, alpha=0.25, levels=[-0.5, 0.5, 1.5])
    ax.scatter(X[:, 0], X[:, 1], c=y, s=18, edgecolors="k", linewidths=0.25)
    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")


def main() -> None:
    # 1. Create the same moons dataset used in the book's example.
    X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=42
    )

    print("CHAPTER 7 — LESSON 1: VOTING CLASSIFIERS")
    print("=" * 55)
    print(f"Dataset: X={X.shape}, y={y.shape}")
    print(f"Train:   {X_train.shape[0]} samples")
    print(f"Test:    {X_test.shape[0]} samples")

    # 2. HARD VOTING: each model casts one class vote.
    hard_voting = VotingClassifier(
        estimators=build_estimators(svc_probability=False),
        voting="hard",
    )
    hard_voting.fit(X_train, y_train)

    print("\nIndividual classifiers (from the fitted hard-voting ensemble):")
    individual_scores: dict[str, float] = {}
    for name, estimator in hard_voting.named_estimators_.items():
        score = estimator.score(X_test, y_test)
        individual_scores[name] = score
        print(f"  {name:>4s}: {score:.3f}")

    hard_predictions = hard_voting.predict(X_test)
    hard_accuracy = accuracy_score(y_test, hard_predictions)
    print(f"\nHard Voting accuracy: {hard_accuracy:.3f}")

    # Inspect the votes for one test sample, like the book does.
    sample = X_test[:1]
    individual_votes = [
        estimator.predict(sample)[0]
        for estimator in hard_voting.estimators_
    ]
    ensemble_vote = hard_voting.predict(sample)[0]
    print("\nOne-sample hard-voting inspection:")
    print(f"  Individual votes [LR, RF, SVC]: {individual_votes}")
    print(f"  Ensemble prediction:             {ensemble_vote}")

    # 3. SOFT VOTING: average estimated class probabilities.
    # SVC needs probability=True to expose predict_proba().
    soft_voting = VotingClassifier(
        estimators=build_estimators(svc_probability=True),
        voting="soft",
    )
    soft_voting.fit(X_train, y_train)

    soft_predictions = soft_voting.predict(X_test)
    soft_accuracy = accuracy_score(y_test, soft_predictions)
    print(f"\nSoft Voting accuracy: {soft_accuracy:.3f}")

    sample_probabilities = soft_voting.predict_proba(sample)[0]
    print("Soft-voting averaged probabilities for the first test sample:")
    print(f"  Class 0: {sample_probabilities[0]:.3f}")
    print(f"  Class 1: {sample_probabilities[1]:.3f}")

    # 4. Summary and diagnostic report.
    print("\nACCURACY SUMMARY")
    print("-" * 55)
    for name, score in individual_scores.items():
        print(f"{name:>12s}: {score:.3f}")
    print(f"{'hard voting':>12s}: {hard_accuracy:.3f}")
    print(f"{'soft voting':>12s}: {soft_accuracy:.3f}")

    print("\nHard-voting confusion matrix:")
    print(confusion_matrix(y_test, hard_predictions))
    print("\nHard-voting classification report:")
    print(classification_report(y_test, hard_predictions, digits=3))

    # 5. Plot training data and learned decision boundaries.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plot_decision_boundary(axes[0], hard_voting, X_train, y_train, "Hard Voting")
    plot_decision_boundary(axes[1], soft_voting, X_train, y_train, "Soft Voting")
    fig.suptitle("Voting Classifiers — Decision Boundaries", fontsize=14)
    fig.tight_layout()
    output_path = "lesson_7_1_voting_boundaries.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"\nSaved visualization: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
