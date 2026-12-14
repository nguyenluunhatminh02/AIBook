#!/usr/bin/env python3
"""Chapter 10 lab: build a dynamic Wide & Deep model by subclassing keras.Model."""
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


def load_data(synthetic: bool):
    if synthetic:
        return make_regression(n_samples=5000, n_features=8, noise=18.0, random_state=42)
    try:
        return fetch_california_housing(return_X_y=True)
    except Exception as exc:
        raise RuntimeError("Cannot fetch California Housing; use --synthetic for an offline demo.") from exc


def create_model_class(tf):
    class WideAndDeepModel(tf.keras.Model):
        def __init__(self, units: int = 30, activation: str = "relu", **kwargs):
            super().__init__(**kwargs)
            self.norm_wide = tf.keras.layers.Normalization(name="norm_wide")
            self.norm_deep = tf.keras.layers.Normalization(name="norm_deep")
            self.hidden1 = tf.keras.layers.Dense(units, activation=activation, name="hidden1")
            self.hidden2 = tf.keras.layers.Dense(units, activation=activation, name="hidden2")
            self.concat = tf.keras.layers.Concatenate(name="concat")
            self.main_output = tf.keras.layers.Dense(1, name="main_output")
            self.aux_output = tf.keras.layers.Dense(1, name="aux_output")

        def call(self, inputs, training: bool = False):
            input_wide, input_deep = inputs
            wide = self.norm_wide(input_wide)
            deep = self.norm_deep(input_deep)
            hidden = self.hidden1(deep)
            hidden = self.hidden2(hidden)
            merged = self.concat([wide, hidden])
            return self.main_output(merged), self.aux_output(hidden)

    return WideAndDeepModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(42)
    root = Path(__file__).resolve().parent
    output_dir = root / "outputs" / "chapter10"
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_data(args.synthetic)
    X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.1765, random_state=42
    )
    if args.fast:
        X_train, y_train = X_train[:3000], y_train[:3000]
        X_valid, y_valid = X_valid[:1000], y_valid[:1000]
        X_test, y_test = X_test[:1000], y_test[:1000]

    X_train_wide, X_train_deep = X_train[:, :5], X_train[:, 2:8]
    X_valid_wide, X_valid_deep = X_valid[:, :5], X_valid[:, 2:8]
    X_test_wide, X_test_deep = X_test[:, :5], X_test[:, 2:8]

    WideAndDeepModel = create_model_class(tf)
    model = WideAndDeepModel(units=30, activation="relu", name="wide_deep_subclassed")
    model.norm_wide.adapt(X_train_wide)
    model.norm_deep.adapt(X_train_deep)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=["mse", "mse"],
        loss_weights=[0.9, 0.1],
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )

    # Build variables before displaying the model summary.
    _ = model((X_train_wide[:1], X_train_deep[:1]))
    model.summary()
    history = model.fit(
        (X_train_wide, X_train_deep), (y_train, y_train),
        validation_data=((X_valid_wide, X_valid_deep), (y_valid, y_valid)),
        epochs=args.epochs,
        batch_size=32,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )],
    )
    results = model.evaluate(
        (X_test_wide, X_test_deep), (y_test, y_test),
        verbose=0, return_dict=True,
    )
    print("\n=== Subclassing API evaluation ===")
    for name, value in results.items():
        print(f"{name}: {value:.4f}")

    main_pred, aux_pred = model((X_test_wide[:5], X_test_deep[:5]), training=False)
    print("Main predictions:", np.round(main_pred.numpy().ravel(), 3))
    print("Auxiliary predictions:", np.round(aux_pred.numpy().ravel(), 3))
    weights_path = output_dir / "wide_deep_subclassed.weights.h5"
    model.save_weights(weights_path)
    print("Saved weights:", weights_path)
    print("Note: a custom subclassed model needs its class definition when it is reconstructed.")
    print("Completed epochs:", len(history.history.get("loss", [])))


if __name__ == "__main__":
    main()
