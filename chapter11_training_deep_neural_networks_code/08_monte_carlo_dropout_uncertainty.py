#!/usr/bin/env python3
"""Chapter 11 lab 08: Monte Carlo Dropout for predictive uncertainty."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf


class MCDropout(tf.keras.layers.Dropout):
    """Dropout that remains active during inference.

    Use this layer in place of Dropout when the model also contains layers
    such as BatchNormalization that should not be switched into training mode
    during Monte Carlo inference.
    """
    def call(self, inputs, training=False):  # noqa: FBT002 - override Keras API
        return super().call(inputs, training=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = x_train[:15000].astype("float32") / 255.0
    y_train = y_train[:15000]
    x_test = x_test[:1000].astype("float32") / 255.0
    y_test = y_test[:1000]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(300, activation="relu", kernel_initializer="he_normal"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(100, activation="relu", kernel_initializer="he_normal"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_split=0.1, epochs=args.epochs, batch_size=128, verbose=2)

    # This simple model has no BatchNormalization, so model(..., training=True)
    # safely activates its Dropout layers for every Monte Carlo forward pass.
    mc_probabilities = np.stack([
        model(x_test, training=True).numpy() for _ in range(args.samples)
    ], axis=0)
    mean_probabilities = mc_probabilities.mean(axis=0)
    std_probabilities = mc_probabilities.std(axis=0)
    predictions = mean_probabilities.argmax(axis=1)
    confidence = mean_probabilities.max(axis=1)
    uncertainty = std_probabilities.mean(axis=1)
    accuracy = float(np.mean(predictions == y_test))

    print(f"MC samples: {args.samples}")
    print(f"Accuracy on selected test subset: {accuracy:.4f}")
    print("Most uncertain sample indices:", np.argsort(uncertainty)[-10:][::-1].tolist())
    print("First five mean confidence values:", np.round(confidence[:5], 3))
    print("First five uncertainty values:", np.round(uncertainty[:5], 3))
    np.savez_compressed(
        args.output_dir / "mc_dropout_predictions.npz",
        mean_probabilities=mean_probabilities,
        std_probabilities=std_probabilities,
        predictions=predictions,
        uncertainty=uncertainty,
    )
    model.save(args.output_dir / "dropout_classifier.keras")
    print("Saved predictions and model to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
