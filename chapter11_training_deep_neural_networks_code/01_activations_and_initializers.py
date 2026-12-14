#!/usr/bin/env python3
"""Chapter 11 lab 01: activation functions and variance-scaled initialization."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def activation_curves(output_path: Path) -> None:
    z = np.linspace(-5, 5, 600)
    functions = {
        "sigmoid": tf.keras.activations.sigmoid(z).numpy(),
        "tanh": tf.keras.activations.tanh(z).numpy(),
        "ReLU": tf.keras.activations.relu(z).numpy(),
        "ELU": tf.keras.activations.elu(z).numpy(),
        "SELU": tf.keras.activations.selu(z).numpy(),
        "Swish": tf.keras.activations.swish(z).numpy(),
        "GELU": tf.keras.activations.gelu(z).numpy(),
    }
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, values in functions.items():
        ax.plot(z, values, label=name)
    ax.axhline(0, linewidth=0.7)
    ax.axvline(0, linewidth=0.7)
    ax.set_xlabel("z")
    ax.set_ylabel("Activation(z)")
    ax.set_title("Chapter 11 activation functions")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def get_initializer(activation: str) -> str:
    if activation == "selu":
        return "lecun_normal"
    if activation in {"relu", "leaky_relu", "elu", "swish", "gelu"}:
        return "he_normal"
    return "glorot_uniform"


def build_model(activation: str) -> tf.keras.Model:
    initializer = get_initializer(activation)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(64, activation=activation, kernel_initializer=initializer),
        tf.keras.layers.Dense(64, activation=activation, kernel_initializer=initializer),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    activation_curves(args.output_dir / "activation_functions.png")
    X, y = make_moons(n_samples=3000, noise=0.22, random_state=42)
    X = StandardScaler().fit_transform(X).astype("float32")
    y = y.astype("float32")
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    rows = []
    for activation in ["relu", "elu", "selu", "swish", "gelu"]:
        print(f"\nTraining activation={activation}, initializer={get_initializer(activation)}")
        model = build_model(activation)
        history = model.fit(
            X_train, y_train,
            validation_data=(X_valid, y_valid),
            epochs=args.epochs,
            batch_size=64,
            verbose=0,
        )
        loss, accuracy = model.evaluate(X_valid, y_valid, verbose=0)
        rows.append((activation, loss, accuracy))
        plt.plot(history.history["val_accuracy"], label=activation)

    plt.xlabel("Epoch")
    plt.ylabel("Validation accuracy")
    plt.title("Activation function comparison on make_moons")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "activation_training_comparison.png", dpi=160)
    plt.close()

    print("\nActivation | validation loss | validation accuracy")
    for name, loss, accuracy in rows:
        print(f"{name:10s} | {loss:.4f} | {accuracy:.4f}")
    print("Plots saved to", args.output_dir.resolve())


if __name__ == "__main__":
    main()
