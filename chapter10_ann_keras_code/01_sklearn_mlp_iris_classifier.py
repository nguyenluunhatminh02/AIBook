#!/usr/bin/env python3
"""Chapter 10 lab: classification MLP with Scikit-Learn."""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(10,),
            activation="relu",
            solver="adam",
            learning_rate_init=0.01,
            max_iter=1500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=42,
        ),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("=== Scikit-Learn MLPClassifier – Iris ===")
    print("Train shape:", X_train.shape)
    print("Test shape: ", X_test.shape)
    print("Accuracy:   ", round(accuracy_score(y_test, predictions), 4))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions, target_names=load_iris().target_names))

    sample = X_test[:5]
    probabilities = model.predict_proba(sample)
    print("First five probability rows:\n", np.round(probabilities, 3))


if __name__ == "__main__":
    main()
