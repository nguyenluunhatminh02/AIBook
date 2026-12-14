#!/usr/bin/env python3
"""Chapter 10 lab: Fashion-MNIST classifier using the Keras Sequential API."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def require_tensorflow():
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is not installed. Activate your environment and run: "
            "python -m pip install -r requirements-tensorflow.txt"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fast", action="store_true", help="Use a smaller subset for a quick smoke test.")
    args = parser.parse_args()

    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(42)
    root = Path(__file__).resolve().parent
    output_dir = root / "outputs" / "chapter10"
    output_dir.mkdir(parents=True, exist_ok=True)

    (X_full, y_full), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    X_train, y_train = X_full[:-5000], y_full[:-5000]
    X_valid, y_valid = X_full[-5000:], y_full[-5000:]

    X_train = X_train.astype("float32") / 255.0
    X_valid = X_valid.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    if args.fast:
        X_train, y_train = X_train[:10000], y_train[:10000]
        X_valid, y_valid = X_valid[:2000], y_valid[:2000]
        X_test, y_test = X_test[:2000], y_test[:2000]

    class_names = [
        "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
        "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
    ]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(300, activation="relu"),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="fashion_mnist_mlp")

    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    best_model_path = output_dir / "fashion_mnist_best.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path), monitor="val_accuracy",
            mode="max", save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True,
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
    )

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print("\n=== Fashion-MNIST test metrics ===")
    print(f"test_loss={test_loss:.4f} test_accuracy={test_accuracy:.4f}")

    probabilities = model.predict(X_test[:5], verbose=0)
    predicted_ids = probabilities.argmax(axis=1)
    print("First five predictions:")
    for index, (class_id, confidence) in enumerate(zip(predicted_ids, probabilities.max(axis=1))):
        print(f"  sample {index}: {class_names[int(class_id)]} ({confidence:.3f})")

    final_path = output_dir / "fashion_mnist_final.keras"
    model.save(final_path)
    print("Best checkpoint:", best_model_path)
    print("Saved final model:", final_path)
    print("Completed epochs:", len(history.history.get("loss", [])))


if __name__ == "__main__":
    main()
