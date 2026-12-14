#!/usr/bin/env python3
"""Chapter 10 exercise lab: train a deeper MLP on MNIST with callbacks."""
from __future__ import annotations

import argparse
from pathlib import Path


def require_tensorflow():
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise SystemExit("TensorFlow is missing. Install requirements-tensorflow.txt.") from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(42)
    root = Path(__file__).resolve().parent
    output_dir = root / "outputs" / "chapter10"
    output_dir.mkdir(parents=True, exist_ok=True)

    (X_train_full, y_train_full), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
    X_train, y_train = X_train_full[:-5000], y_train_full[:-5000]
    X_valid, y_valid = X_train_full[-5000:], y_train_full[-5000:]
    X_train = X_train.astype("float32") / 255.0
    X_valid = X_valid.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    if args.fast:
        X_train, y_train = X_train[:12000], y_train[:12000]
        X_valid, y_valid = X_valid[:2500], y_valid[:2500]
        X_test, y_test = X_test[:2500], y_test[:2500]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(300, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(200, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="deep_mnist_mlp")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "deep_mnist_best.keras"),
            monitor="val_accuracy", mode="max", save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True,
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(output_dir / "mnist_logs")),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=args.epochs,
        batch_size=128,
        callbacks=callbacks,
    )
    metrics = model.evaluate(X_test, y_test, verbose=0, return_dict=True)
    print("\nTest metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("Completed epochs:", len(history.history.get("loss", [])))
    print("Best checkpoint:", output_dir / "deep_mnist_best.keras")
    print("TensorBoard: tensorboard --logdir", output_dir / "mnist_logs")


if __name__ == "__main__":
    main()
