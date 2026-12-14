"""Chapter 7 - Lesson 3: Out-of-Bag (OOB) Evaluation

Code-first lab based on Hands-On Machine Learning, 3rd Edition, Chapter 7.
Dataset: Scikit-Learn make_moons (no external download required).
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main() -> None:
    # 1. Generate data and create a held-out test set.
    X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=42
    )

    print("CHAPTER 7 — LESSON 3: OUT-OF-BAG EVALUATION")
    print("=" * 58)
    print(f"Full dataset : X={X.shape}, y={y.shape}")
    print(f"Training set : {X_train.shape[0]} samples")
    print(f"Test set     : {X_test.shape[0]} samples")

    # 2. Train a bagging ensemble and ask sklearn to compute OOB evaluation.
    # With bootstrap=True, every tree draws a bootstrap sample (with replacement).
    # OOB instances are training rows not drawn for a particular tree.
    bag_clf = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=500,
        oob_score=True,
        n_jobs=-1,
        random_state=42,
    )
    bag_clf.fit(X_train, y_train)

    # 3. Compare OOB estimate with accuracy on the separate test set.
    oob_accuracy = bag_clf.oob_score_
    y_test_pred = bag_clf.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    print("\nMODEL PERFORMANCE")
    print("-" * 58)
    print(f"Number of trees : {len(bag_clf.estimators_)}")
    print(f"OOB accuracy    : {oob_accuracy:.3f}")
    print(f"Test accuracy   : {test_accuracy:.3f}")
    print(f"Absolute gap    : {abs(oob_accuracy - test_accuracy):.3f}")

    # 4. Inspect OOB class-probability estimates for training instances.
    oob_probas = bag_clf.oob_decision_function_
    missing_rows = np.isnan(oob_probas).any(axis=1)
    covered_rows = (~missing_rows).sum()

    print("\nOOB DECISION FUNCTION")
    print("-" * 58)
    print("Shape:", oob_probas.shape)
    print("Rows with at least one missing probability:", int(missing_rows.sum()))
    print("Rows with OOB predictions:", int(covered_rows))
    print("First 5 OOB probability rows:")
    print(np.array2string(oob_probas[:5], precision=3, suppress_small=True))

    # 5. Demonstrate the approximate bootstrap sampling proportion.
    # Expected fraction of unique rows in a bootstrap sample of size m:
    # 1 - (1 - 1/m)^m, which approaches 1 - exp(-1) ~= 0.632.
    m = len(X_train)
    expected_in_bag_fraction = 1.0 - (1.0 - 1.0 / m) ** m
    expected_oob_fraction = 1.0 - expected_in_bag_fraction

    print("\nBOOTSTRAP FRACTIONS (THEORETICAL EXPECTATION)")
    print("-" * 58)
    print(f"Expected in-bag fraction : {expected_in_bag_fraction:.3f}")
    print(f"Expected OOB fraction    : {expected_oob_fraction:.3f}")

    print("\nInterpretation:")
    print("- OOB score estimates generalization using predictions from trees")
    print("  that did not train on the corresponding training instance.")
    print("- Test accuracy is measured on a separate held-out test set.")
    print("- The two values need not be identical; they are estimates from")
    print("  different evaluation samples and can differ due to sampling variation.")


if __name__ == "__main__":
    main()
