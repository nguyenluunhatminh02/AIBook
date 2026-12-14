#!/usr/bin/env python3
"""Chapter 10 lab: California Housing regression MLP with Keras Sequential API."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_california_housing, make_regression
from sklearn.model_selection import train_test_split


def require_tensorflow():
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise SystemExit("TensorFlow is missing. Install requirements-tensorflow.txt.") from exc


def load_housing(use_synthetic: bool):
    if use_synthetic:
        return make_regression(
            n_samples=6000, n_features=8, n_informative=6,
            noise=20.0, random_state=42
        )
    try:
        return fetch_california_housing(return_X_y=True)
    except Exception as exc:
        raise RuntimeError(
            "Could not fetch California Housing. Try --synthetic for an offline run."
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(42)
    root = Path(__file__).resolve().parent
    output_dir = root / "outputs" / "chapter10"
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_housing(args.synthetic)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.1765, random_state=42
    )  # approximately 70/15/15 overall

    if args.fast:
        X_train, y_train = X_train[:3000], y_train[:3000]
        X_valid, y_valid = X_valid[:1000], y_valid[:1000]
        X_test, y_test = X_test[:1000], y_test[:1000]

    normalization = tf.keras.layers.Normalization()
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train.shape[1],)),
        normalization,
        tf.keras.layers.Dense(50, activation="relu"),
        tf.keras.layers.Dense(50, activation="relu"),
        tf.keras.layers.Dense(50, activation="relu"),
        tf.keras.layers.Dense(1),
    ], name="california_housing_mlp")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    normalization.adapt(X_train)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=args.epochs,
        batch_size=32,
        callbacks=callbacks,
    )
    test_results = model.evaluate(X_test, y_test, verbose=0, return_dict=True)
    print("\n=== Test metrics ===")
    for name, value in test_results.items():
        print(f"{name}: {value:.4f}")

    predictions = model.predict(X_test[:5], verbose=0).ravel()
    print("First five predictions:", np.round(predictions, 3))
    model_path = output_dir / "california_housing_sequential.keras"
    model.save(model_path)
    print("Saved model:", model_path)
    print("Completed epochs:", len(history.history.get("loss", [])))


if __name__ == "__main__":
    main()
