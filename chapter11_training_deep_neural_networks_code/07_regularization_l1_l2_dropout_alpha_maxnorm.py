#!/usr/bin/env python3
"""Chapter 11 lab 07: L1/L2, Dropout, AlphaDropout, and Max-Norm."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf


def make_model(kind: str) -> tuple[tf.keras.Model, tf.keras.optimizers.Optimizer]:
    layers = [tf.keras.layers.Input(shape=(28, 28)), tf.keras.layers.Flatten()]
    if kind == "selu_alpha_dropout":
        for units in (300, 100):
            layers.extend([
                tf.keras.layers.Dense(units, activation="selu", kernel_initializer="lecun_normal"),
                tf.keras.layers.AlphaDropout(0.1),
            ])
        optimizer = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    else:
        regularizer = tf.keras.regularizers.l1_l2(l1=1e-5, l2=1e-4) if kind == "l1_l2" else None
        constraint = tf.keras.constraints.max_norm(1.0) if kind == "max_norm" else None
        for units in (300, 100):
            layers.append(tf.keras.layers.Dense(
                units,
                activation="relu",
                kernel_initializer="he_normal",
                kernel_regularizer=regularizer,
                kernel_constraint=constraint,
            ))
            if kind == "dropout":
                layers.append(tf.keras.layers.Dropout(0.3))
        if kind == "dropout":
            optimizer = tf.keras.optimizers.Adam(1e-3)
        elif kind == "l1_l2":
            # The book cautions against combining ordinary L2 regularization with Adam variants.
            optimizer = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
        else:
            optimizer = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    layers.append(tf.keras.layers.Dense(10, activation="softmax"))
    model = tf.keras.Sequential(layers)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model, optimizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = x_train[:args.train_limit].astype("float32") / 255.0
    y_train = y_train[:args.train_limit]
    x_test = x_test[:4000].astype("float32") / 255.0
    y_test = y_test[:4000]

    results = {}
    for kind in ["baseline", "l1_l2", "dropout", "selu_alpha_dropout", "max_norm"]:
        print(f"Training {kind}...")
        tf.keras.utils.set_random_seed(42)
        model, _ = make_model(kind)
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
        history = model.fit(
            x_train, y_train, validation_split=0.15,
            epochs=args.epochs, batch_size=128,
            callbacks=[early_stopping], verbose=2,
        )
        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
        results[kind] = history.history
        print(f"{kind}: test_loss={test_loss:.4f}, test_accuracy={test_accuracy:.4f}")

    for kind, history in results.items():
        plt.plot(history["val_loss"], marker=".", label=kind)
    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("Regularization comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output_dir / "regularization_comparison.png", dpi=160)
    plt.close()
    print("Saved", args.output_dir / "regularization_comparison.png")


if __name__ == "__main__":
    main()
