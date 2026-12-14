#!/usr/bin/env python3
"""Chapter 11 lab 09: practical deep-MLP training template.

Combines He initialization, ReLU, Batch Normalization, AdamW, callbacks,
checkpointing, and TensorBoard. These are practical defaults to experiment
with, not universal rules.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf


def build_model() -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(300, kernel_initializer="he_normal", use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dense(100, kernel_initializer="he_normal", use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Activation("relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="chapter11_deep_mlp")
    optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--train-limit", type=int, default=20000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = x_train_full[:args.train_limit].astype("float32") / 255.0
    y_train = y_train_full[:args.train_limit]
    x_test = x_test[:5000].astype("float32") / 255.0
    y_test = y_test[:5000]

    model = build_model()
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    log_dir = args.output_dir / "tensorboard_logs" / run_name
    checkpoint_path = args.output_dir / "best.weights.h5"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path), monitor="val_loss", save_best_only=True,
            save_weights_only=True, verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(log_dir), histogram_freq=1),
    ]

    history = model.fit(
        x_train, y_train,
        validation_split=0.15,
        epochs=args.epochs,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )
    test_results = model.evaluate(x_test, y_test, verbose=0, return_dict=True)
    print("Test results:", test_results)
    model.save(args.output_dir / "final_model.keras")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "training_curves.png", dpi=160)
    plt.close(fig)
    print("TensorBoard command:")
    print(f"  tensorboard --logdir '{args.output_dir / 'tensorboard_logs'}'")
    print("Saved model and curves in", args.output_dir.resolve())


if __name__ == "__main__":
    main()
