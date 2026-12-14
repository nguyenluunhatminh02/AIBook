"""Keras preprocessing for numerical features.

Covers Normalization, Discretization, CategoryEncoding, and embedding
preprocessing inside a deployable Keras model.
Run: python 06_keras_numeric_preprocessing.py --epochs 5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)

    rng = np.random.default_rng(42)
    X = rng.normal(size=(5_000, 4)).astype(np.float32)
    y = (2.0 * X[:, 0] - 0.7 * X[:, 1] + 0.2 * X[:, 2] ** 2).astype(np.float32)
    X_train, X_valid = X[:4_000], X[4_000:]
    y_train, y_valid = y[:4_000], y[4_000:]

    # adapt() learns mean and variance from training data only.
    normalization = tf.keras.layers.Normalization(axis=-1, name="normalize")
    normalization.adapt(X_train)

    # Map a numerical age feature into bins, then one-hot encode the bins.
    ages = tf.constant([[10.0], [18.0], [37.0], [50.0], [93.0]])
    discretize = tf.keras.layers.Discretization(bin_boundaries=[18.0, 50.0])
    age_bins = discretize(ages)
    one_hot = tf.keras.layers.CategoryEncoding(num_tokens=3, output_mode="one_hot")
    print("Age bins:", age_bins.numpy().ravel().tolist())
    print("One-hot age bins:\n", one_hot(age_bins).numpy())

    # Keep preprocessing layers in the model so serving receives raw features.
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(4,)),
        normalization,
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    model.fit(X_train, y_train, validation_data=(X_valid, y_valid), epochs=args.epochs, batch_size=32)

    print("Raw input prediction:", model(X_valid[:3]).numpy().ravel())
    output = Path("models/numeric_preprocessing_model.keras")
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print("Saved preprocessing + model:", output)


if __name__ == "__main__":
    main()
