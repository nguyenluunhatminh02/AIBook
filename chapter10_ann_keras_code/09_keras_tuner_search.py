#!/usr/bin/env python3
"""Chapter 10 lab: hyperparameter tuning with Keras Tuner RandomSearch or Hyperband.

Install the optional dependency with: pip install keras-tuner
"""
from __future__ import annotations

import argparse
from pathlib import Path


def require_dependencies():
    try:
        import tensorflow as tf
        import keras_tuner as kt
        return tf, kt
    except ImportError as exc:
        raise SystemExit(
            "This lab needs TensorFlow and Keras Tuner. Run: "
            "python -m pip install -r requirements-tuning.txt"
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuner", choices=["random", "hyperband"], default="random")
    parser.add_argument("--max-trials", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fast", action="store_true", help="Use smaller train/validation subsets.")
    args = parser.parse_args()

    tf, kt = require_dependencies()
    tf.keras.utils.set_random_seed(42)
    root = Path(__file__).resolve().parent
    output_dir = root / "outputs" / "chapter10"
    output_dir.mkdir(parents=True, exist_ok=True)
    tuner_dir = output_dir / "keras_tuner"
    tensorboard_dir = tuner_dir / "tensorboard"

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

    def build_model(hp):
        n_hidden = hp.Int("n_hidden", min_value=0, max_value=5, default=2)
        n_neurons = hp.Int("n_neurons", min_value=32, max_value=160, step=32, default=64)
        learning_rate = hp.Float(
            "learning_rate", min_value=1e-4, max_value=1e-2,
            sampling="log", default=1e-3,
        )
        optimizer_name = hp.Choice("optimizer", values=["adam", "sgd"], default="adam")

        if optimizer_name == "adam":
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        else:
            optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)

        model = tf.keras.Sequential(name="tunable_fashion_mnist_mlp")
        model.add(tf.keras.layers.Input(shape=(28, 28)))
        model.add(tf.keras.layers.Flatten())
        for _ in range(n_hidden):
            model.add(tf.keras.layers.Dense(n_neurons, activation="relu"))
        model.add(tf.keras.layers.Dense(10, activation="softmax"))
        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    common = dict(
        hypermodel=build_model,
        objective="val_accuracy",
        seed=42,
        overwrite=True,
        directory=str(tuner_dir),
        project_name=args.tuner,
    )
    if args.tuner == "random":
        tuner = kt.RandomSearch(max_trials=args.max_trials, **common)
    else:
        tuner = kt.Hyperband(
            max_epochs=args.epochs,
            factor=3,
            hyperband_iterations=1,
            **common,
        )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3),
        tf.keras.callbacks.TensorBoard(log_dir=str(tensorboard_dir)),
    ]
    tuner.search(
        X_train, y_train,
        epochs=args.epochs,
        validation_data=(X_valid, y_valid),
        callbacks=callbacks,
        verbose=1,
    )

    print("\n=== Best hyperparameters ===")
    for index, hp in enumerate(tuner.get_best_hyperparameters(num_trials=3), start=1):
        print(f"Top {index}: {hp.values}")

    best_model = tuner.get_best_models(num_models=1)[0]
    test_loss, test_accuracy = best_model.evaluate(X_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    model_path = output_dir / f"fashion_mnist_best_tuned_{args.tuner}.keras"
    best_model.save(model_path)
    print("Saved best tuned model:", model_path)
    print("TensorBoard logs:", tensorboard_dir)
    print("Start TensorBoard with: tensorboard --logdir", tensorboard_dir)


if __name__ == "__main__":
    main()
