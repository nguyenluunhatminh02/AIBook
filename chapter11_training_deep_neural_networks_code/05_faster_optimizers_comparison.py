#!/usr/bin/env python3
"""Chapter 11 lab 05: compare common optimizers on the same small task."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def build_model(optimizer: tf.keras.optimizers.Optimizer) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal"),
        tf.keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    X, y = make_moons(n_samples=5000, noise=0.25, random_state=42)
    X = StandardScaler().fit_transform(X).astype("float32")
    y = y.astype("float32")
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    optimizer_factories = {
        "SGD momentum": lambda: tf.keras.optimizers.SGD(learning_rate=0.03, momentum=0.9),
        "Nesterov": lambda: tf.keras.optimizers.SGD(learning_rate=0.03, momentum=0.9, nesterov=True),
        "AdaGrad": lambda: tf.keras.optimizers.Adagrad(learning_rate=0.01),
        "RMSprop": lambda: tf.keras.optimizers.RMSprop(learning_rate=0.001, rho=0.9),
        "Adam": lambda: tf.keras.optimizers.Adam(learning_rate=0.001),
        "Nadam": lambda: tf.keras.optimizers.Nadam(learning_rate=0.001),
        "AdamW": lambda: tf.keras.optimizers.AdamW(learning_rate=0.001, weight_decay=1e-4),
    }

    results = {}
    for name, factory in optimizer_factories.items():
        print(f"Training with {name}...")
        tf.keras.utils.set_random_seed(42)
        model = build_model(factory())
        history = model.fit(X_train, y_train, validation_data=(X_valid, y_valid), epochs=args.epochs, batch_size=64, verbose=0)
        loss, accuracy = model.evaluate(X_valid, y_valid, verbose=0)
        results[name] = history.history["val_loss"]
        print(f"  validation_loss={loss:.4f}, validation_accuracy={accuracy:.4f}")

    for name, values in results.items():
        plt.plot(values, label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation binary cross-entropy")
    plt.title("Optimizer comparison (same architecture and data split)")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(args.output_dir / "optimizer_comparison.png", dpi=160)
    plt.close()
    print("Saved", args.output_dir / "optimizer_comparison.png")


if __name__ == "__main__":
    main()
