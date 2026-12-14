#!/usr/bin/env python3
"""Chapter 10 lab: regression MLP with Scikit-Learn on California Housing."""
from __future__ import annotations

import argparse
import numpy as np
from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_data(use_synthetic: bool):
    if use_synthetic:
        return make_regression(
            n_samples=5000, n_features=8, n_informative=6,
            noise=15.0, random_state=42
        )
    try:
        return fetch_california_housing(return_X_y=True)
    except Exception as exc:
        raise RuntimeError(
            "Could not download California Housing. Re-run with --synthetic "
            "for an offline demonstration, or check your internet connection."
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Use generated regression data (no download).")
    args = parser.parse_args()

    X, y = load_data(args.synthetic)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(50, 50, 50),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            alpha=1e-4,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
        ),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("=== Scikit-Learn MLPRegressor ===")
    print("Dataset:", "synthetic regression" if args.synthetic else "California Housing")
    print("Train shape:", X_train.shape)
    print("Test shape: ", X_test.shape)
    print("Test RMSE:  ", round(float(rmse), 4))
    print("First five actual:", np.round(y_test[:5], 3))
    print("First five predicted:", np.round(predictions[:5], 3))


if __name__ == "__main__":
    main()
