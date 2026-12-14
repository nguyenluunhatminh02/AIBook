"""Chapter 7, Lesson 2: Bagging and Pasting

Code-first lab based on Hands-On Machine Learning, 3rd edition, Chapter 7.
- Uses the make_moons dataset
- Compares a single Decision Tree with Bagging and Pasting ensembles
- Demonstrates sampling with and without replacement
- Saves a decision-boundary visualization next to this script

Run:
    pip install numpy matplotlib scikit-learn
    python lesson_7_2_bagging_pasting.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
N_ESTIMATORS = 500
MAX_SAMPLES = 100


def demonstrate_sampling() -> None:
    """Show the distinction between bootstrap and non-bootstrap sampling."""
    rng = np.random.default_rng(RANDOM_STATE)
    population = np.arange(10)

    with_replacement = rng.choice(
        population, size=10, replace=True
    )
    without_replacement = rng.choice(
        population, size=10, replace=False
    )

    print("\n1. SAMPLING DEMONSTRATION")
    print("Population:", population.tolist())
    print("With replacement (bagging):", with_replacement.tolist())
    print("Unique sampled rows:", len(np.unique(with_replacement)))
    print("Without replacement (pasting):", without_replacement.tolist())
    print("Unique sampled rows:", len(np.unique(without_replacement)))
    print("Note: different estimators can still sample the same row.")


def make_ensemble(bootstrap: bool) -> BaggingClassifier:
    """Construct a BaggingClassifier (bootstrap=True) or Pasting ensemble."""
    return BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        n_estimators=N_ESTIMATORS,
        max_samples=MAX_SAMPLES,
        bootstrap=bootstrap,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def plot_decision_boundaries(models, X, y, output_path: Path) -> None:
    """Plot the decision regions for a single tree, bagging, and pasting."""
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, len(models), figsize=(16, 4.8), sharex=True, sharey=True)
    for ax, (name, model) in zip(axes, models.items()):
        predictions = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, predictions, alpha=0.25, levels=[-0.5, 0.5, 1.5])
        ax.scatter(X[:, 0], X[:, 1], c=y, s=18, edgecolors="k", linewidths=0.25)
        ax.set_title(name)
        ax.set_xlabel("Feature 1")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Feature 2")
    fig.suptitle("Decision Tree vs Bagging vs Pasting", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("CHAPTER 7 — LESSON 2: BAGGING AND PASTING")
    print("=" * 52)

    demonstrate_sampling()

    # Same dataset and split for fair comparison.
    X, y = make_moons(n_samples=500, noise=0.30, random_state=RANDOM_STATE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=RANDOM_STATE
    )

    print("\n2. DATASET")
    print(f"Full dataset : X={X.shape}, y={y.shape}")
    print(f"Training set : {X_train.shape[0]} samples")
    print(f"Test set     : {X_test.shape[0]} samples")
    print(f"Estimators   : {N_ESTIMATORS}")
    print(f"Samples/tree : {MAX_SAMPLES}")

    # Baseline: one Decision Tree trained on the complete training set.
    single_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    single_tree.fit(X_train, y_train)

    # Bagging: sample with replacement within each estimator's subset.
    bagging = make_ensemble(bootstrap=True)
    bagging.fit(X_train, y_train)

    # Pasting: sample without replacement within each estimator's subset.
    pasting = make_ensemble(bootstrap=False)
    pasting.fit(X_train, y_train)

    models = {
        "Single Decision Tree": single_tree,
        "Bagging (with replacement)": bagging,
        "Pasting (without replacement)": pasting,
    }

    print("\n3. MODEL PERFORMANCE")
    print(f"{'Model':34s} {'Train Acc.':>11s} {'Test Acc.':>10s}")
    print("-" * 58)
    for name, model in models.items():
        train_accuracy = accuracy_score(y_train, model.predict(X_train))
        test_accuracy = accuracy_score(y_test, model.predict(X_test))
        print(f"{name:34s} {train_accuracy:10.3f} {test_accuracy:10.3f}")

    # Inspect the first few trees in the bagging ensemble.
    print("\n4. ENSEMBLE INSPECTION")
    print("Bagging fitted estimators:", len(bagging.estimators_))
    print("Pasting fitted estimators:", len(pasting.estimators_))
    print("Bagging base estimator:", type(bagging.estimators_[0]).__name__)
    print("Bagging uses bootstrap:", bagging.bootstrap)
    print("Pasting uses bootstrap:", pasting.bootstrap)

    # Save the visualization alongside this script.
    output_path = Path(__file__).with_name("lesson_7_2_bagging_pasting.png")
    plot_decision_boundaries(models, X, y, output_path)
    print("\n5. VISUALIZATION")
    print(f"Saved decision-boundary plot: {output_path}")

    print("\nKEY TAKEAWAYS")
    print("- Bagging samples training rows with replacement (bootstrap=True).")
    print("- Pasting samples training rows without replacement (bootstrap=False).")
    print("- Each estimator is trained on a different random subset.")
    print("- Classification predictions are aggregated by voting.")
    print("- Compare test accuracy; an ensemble is not guaranteed to win on every split.")


if __name__ == "__main__":
    main()
