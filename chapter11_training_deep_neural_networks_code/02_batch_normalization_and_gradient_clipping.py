#!/usr/bin/env python3
"""Chapter 11 lab 02: Batch Normalization and gradient clipping on Fashion MNIST."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf


def load_data(limit: int):
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = x_train[:limit].astype("float32") / 255.0
    y_train = y_train[:limit]
    x_test = x_test[: min(5000, len(x_test))].astype("float32") / 255.0
    y_test = y_test[: len(x_test)]
    return (x_train, y_train), (x_test, y_test)


def build_model(use_batch_norm: bool, clipnorm: float | None) -> tf.keras.Model:
    layers = [tf.keras.layers.Input(shape=(28, 28)), tf.keras.layers.Flatten()]
    for units in (300, 100):
        layers.append(tf.keras.layers.Dense(units, kernel_initializer="he_normal", use_bias=not use_batch_norm))
        if use_batch_norm:
            layers.append(tf.keras.layers.BatchNormalization())
        layers.append(tf.keras.layers.Activation("relu"))
    layers.append(tf.keras.layers.Dense(10, activation="softmax"))
    model = tf.keras.Sequential(layers)
    optimizer = tf.keras.optimizers.SGD(
        learning_rate=0.01, momentum=0.9, nesterov=True, clipnorm=clipnorm
    )
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)
    (x_train, y_train), (x_test, y_test) = load_data(args.train_limit)

    histories = {}
    for name, use_bn, clipnorm in [
        ("baseline", False, None),
        ("batch_norm", True, None),
        ("batch_norm_clipnorm", True, 1.0),
    ]:
        print(f"Training {name} ...")
        model = build_model(use_bn, clipnorm)
        history = model.fit(
            x_train, y_train,
            validation_split=0.15,
            epochs=args.epochs,
            batch_size=128,
            verbose=2,
        )
        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
        histories[name] = history.history
        print(f"{name}: test_loss={test_loss:.4f}, test_accuracy={test_accuracy:.4f}")

    for name, history in histories.items():
        plt.plot(history["val_accuracy"], marker=".", label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy")
    plt.title("Batch Normalization and gradient clipping")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "batch_norm_gradient_clipping.png", dpi=160)
    plt.close()
    print("Saved", args.output_dir / "batch_norm_gradient_clipping.png")


if __name__ == "__main__":
    main()
