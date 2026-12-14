#!/usr/bin/env python3
"""Chapter 10 lab: model saving, checkpoints, early stopping, custom callback, TensorBoard."""
from __future__ import annotations

import argparse
from datetime import datetime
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
    checkpoint_dir = output_dir / "checkpoints"
    log_dir = output_dir / "logs" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    (X_full, y_full), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    X_train, y_train = X_full[:-5000], y_full[:-5000]
    X_valid, y_valid = X_full[-5000:], y_full[-5000:]
    X_train = X_train.astype("float32") / 255.0
    X_valid = X_valid.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    if args.fast:
        X_train, y_train = X_train[:8000], y_train[:8000]
        X_valid, y_valid = X_valid[:1500], y_valid[:1500]
        X_test, y_test = X_test[:1500], y_test[:1500]

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(200, activation="relu"),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="fashion_mnist_callbacks_demo")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class PrintValTrainRatioCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            train_loss = logs.get("loss")
            val_loss = logs.get("val_loss")
            if train_loss is not None and val_loss is not None and train_loss > 0:
                print(f"epoch={epoch + 1} val/train loss ratio={val_loss / train_loss:.3f}")

    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_dir / "best_model.keras"),
        monitor="val_accuracy", mode="max", save_best_only=True,
    )
    early_stopping_cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True,
    )
    tensorboard_cb = tf.keras.callbacks.TensorBoard(
        log_dir=str(log_dir), histogram_freq=1,
    )

    history = model.fit(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=args.epochs,
        batch_size=32,
        callbacks=[checkpoint_cb, early_stopping_cb, tensorboard_cb, PrintValTrainRatioCallback()],
    )

    metrics = model.evaluate(X_test, y_test, verbose=0, return_dict=True)
    print("\nTest results:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    full_model_path = output_dir / "fashion_mnist_callbacks_final.keras"
    weights_path = output_dir / "fashion_mnist_callbacks.weights.h5"
    model.save(full_model_path)
    model.save_weights(weights_path)
    restored = tf.keras.models.load_model(full_model_path)
    print("Reloaded model test metrics:", restored.evaluate(X_test, y_test, verbose=0, return_dict=True))
    print("Saved full model:", full_model_path)
    print("Saved weights:", weights_path)
    print("Best checkpoint:", checkpoint_dir / "best_model.keras")
    print("TensorBoard logs:", log_dir)
    print("Completed epochs:", len(history.history.get("loss", [])))
    print("Start TensorBoard with: tensorboard --logdir", output_dir / "logs")


if __name__ == "__main__":
    main()
