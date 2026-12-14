"""Lesson 6.1 - First Decision Tree (Hands-On ML, Chapter 6)

Run:
    python -m pip install scikit-learn matplotlib pandas
    python lesson_6_1_decision_tree.py

This script trains a DecisionTreeClassifier on the Iris dataset using the
same two petal features and max_depth=2 as the opening example in Chapter 6.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


def main() -> None:
    # 1. Load the Iris dataset
    iris = load_iris(as_frame=True)

    # 2. Select the two petal features used in the book's example
    feature_names = ["petal length (cm)", "petal width (cm)"]
    X = iris.data[feature_names]
    y = iris.target

    print("=== DATASET ===")
    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)
    print("Classes:", list(iris.target_names))
    print("\nFirst five samples:")
    print(X.head())

    # 3. Create and train the Decision Tree
    model = DecisionTreeClassifier(max_depth=2, random_state=42)
    model.fit(X, y)

    # 4. Inspect the fitted model
    print("\n=== MODEL ===")
    print("Training accuracy: {:.3f}".format(model.score(X, y)))
    print("Tree depth:", model.get_depth())
    print("Number of leaves:", model.get_n_leaves())

    # 5. Display the learned decision rules
    print("\n=== DECISION RULES ===")
    print(
        export_text(
            model,
            feature_names=feature_names,
            decimals=2,
        )
    )

    # 6. Predict labels and class probabilities for new flower measurements
    new_flowers = np.array(
        [
            [1.5, 0.3],
            [5.0, 1.5],
            [5.5, 2.0],
        ]
    )
    predictions = model.predict(new_flowers)
    probabilities = model.predict_proba(new_flowers)

    print("=== PREDICTIONS ===")
    for features, prediction, probability in zip(
        new_flowers, predictions, probabilities
    ):
        predicted_name = iris.target_names[prediction]
        probability_text = np.array2string(
            probability, precision=3, suppress_small=True
        )
        print(
            f"Features={features.tolist()} -> {predicted_name}; "
            f"class probabilities={probability_text}"
        )

    # 7. Visualize the trained tree
    plt.figure(figsize=(14, 8))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=list(iris.target_names),
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
    )
    plt.title("Lesson 6.1 - Iris Decision Tree (max_depth=2)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
