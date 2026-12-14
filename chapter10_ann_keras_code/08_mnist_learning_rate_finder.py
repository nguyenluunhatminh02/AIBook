#!/usr/bin/env python3
"""Chapter 10 lab: exponentially increase the learning rate and plot loss."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def require_tensorflow():
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise SystemExit("TensorFlow is missing. Install requirements-tensorflow.txt.") from exc


def build_mnist_model(tf):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(300, activation="relu"),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300, help="Number of mini-batches in the LR range test.")
    parser.add_argument("--start-lr", type=float, default=1e-5)
    parser.add_argument("--end-lr", type=float, default=1.0)
    parser.add_argument("--train-samples", type=int, default=12000)
    args = parser.parse_args()

    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(42)
    root = Path(__file__).resolve().parent
    output_dir = root / "outputs" / "chapter10"
    output_dir.mkdir(parents=True, exist_ok=True)

    (X_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    X_train = X_train[:args.train_samples].astype("float32") / 255.0
    y_train = y_train[:args.train_samples]
    batch_size = 128
    steps = min(args.steps, int(np.ceil(len(X_train) / batch_size)))
    model = build_mnist_model(tf)
    optimizer = tf.keras.optimizers.SGD(learning_rate=args.start_lr)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    class ExponentialLearningRateFinder(tf.keras.callbacks.Callback):
        def __init__(self, start_lr: float, end_lr: float, total_steps: int):
            super().__init__()
            self.start_lr = start_lr
            self.end_lr = end_lr
            self.total_steps = max(total_steps, 1)
            self.step_number = 0
            self.learning_rates: list[float] = []
            self.losses: list[float] = []
            self.best_loss = float("inf")

        def on_train_batch_begin(self, batch, logs=None):
            fraction = min(self.step_number / max(self.total_steps - 1, 1), 1.0)
            lr = self.start_lr * (self.end_lr / self.start_lr) ** fraction
            self.model.optimizer.learning_rate.assign(lr)
            self.current_lr = lr

        def on_train_batch_end(self, batch, logs=None):
            logs = logs or {}
            loss = logs.get("loss")
            if loss is not None and np.isfinite(loss):
                loss = float(loss)
                self.learning_rates.append(float(self.current_lr))
                self.losses.append(loss)
                # Stop if loss diverges well beyond the best value seen so far.
                if self.step_number > 10 and loss > 4.0 * self.best_loss:
                    self.model.stop_training = True
                self.best_loss = min(self.best_loss, loss)
            self.step_number += 1

    finder = ExponentialLearningRateFinder(args.start_lr, args.end_lr, steps)
    model.fit(
        X_train, y_train,
        epochs=1,
        batch_size=batch_size,
        steps_per_epoch=steps,
        callbacks=[finder],
        verbose=1,
    )

    if len(finder.losses) < 2:
        raise RuntimeError("The learning-rate test produced too few batches to plot.")

    # A moving average smooths the noisy mini-batch loss curve.
    window = min(10, max(2, len(finder.losses) // 20))
    smoothed = np.convolve(finder.losses, np.ones(window) / window, mode="valid")
    smoothed_lrs = finder.learning_rates[window - 1:]
    best_index = int(np.argmin(smoothed))
    suggested_lr = smoothed_lrs[best_index]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(finder.learning_rates, finder.losses, alpha=0.3, label="Batch loss")
    ax.plot(smoothed_lrs, smoothed, label="Smoothed loss")
    ax.axvline(suggested_lr, linestyle="--", label=f"Lowest observed loss LR: {suggested_lr:.2g}")
    ax.set_xscale("log")
    ax.set_xlabel("Learning rate (log scale)")
    ax.set_ylabel("Training loss")
    ax.set_title("Exponential learning-rate range test")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plot_path = output_dir / "mnist_learning_rate_finder.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    csv_path = output_dir / "mnist_learning_rate_finder.csv"
    np.savetxt(
        csv_path,
        np.column_stack([finder.learning_rates, finder.losses]),
        delimiter=",", header="learning_rate,loss", comments="",
    )
    print("Batches measured:", len(finder.losses))
    print("Suggested LR (lowest smoothed loss; use a little below divergence in practice):", suggested_lr)
    print("Plot:", plot_path)
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
