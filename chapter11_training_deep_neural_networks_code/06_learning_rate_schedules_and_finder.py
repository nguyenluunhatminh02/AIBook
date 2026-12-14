#!/usr/bin/env python3
"""Chapter 11 lab 06: learning-rate range test and learning-rate schedules."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def make_data():
    X, y = make_moons(n_samples=3500, noise=0.22, random_state=42)
    X = StandardScaler().fit_transform(X).astype("float32")
    y = y.astype("float32")
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def build_model() -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2,)),
        tf.keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal"),
        tf.keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=1e-3, momentum=0.9), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def assign_learning_rate(optimizer, value: float) -> None:
    lr = optimizer.learning_rate
    if hasattr(lr, "assign"):
        lr.assign(value)
    else:
        tf.keras.backend.set_value(lr, value)


class LearningRateRangeTest(tf.keras.callbacks.Callback):
    """Exponentially raises LR during a short run and records mini-batch loss."""

    def __init__(self, start_lr: float, end_lr: float, total_steps: int):
        super().__init__()
        self.start_lr = start_lr
        self.end_lr = end_lr
        self.total_steps = max(2, total_steps)
        self.step = 0
        self.learning_rates: list[float] = []
        self.losses: list[float] = []
        self.best_loss = float("inf")

    def on_train_batch_begin(self, batch, logs=None):
        fraction = min(self.step / (self.total_steps - 1), 1.0)
        lr = self.start_lr * (self.end_lr / self.start_lr) ** fraction
        assign_learning_rate(self.model.optimizer, lr)
        self.learning_rates.append(lr)

    def on_train_batch_end(self, batch, logs=None):
        loss = float((logs or {}).get("loss", np.nan))
        self.losses.append(loss)
        if np.isfinite(loss):
            self.best_loss = min(self.best_loss, loss)
            if loss > max(4.0, self.best_loss * 4.0):
                self.model.stop_training = True
        else:
            self.model.stop_training = True
        self.step += 1


class OneCycleCallback(tf.keras.callbacks.Callback):
    """Simple 1cycle-style LR schedule: rise, fall, then a final small LR."""

    def __init__(self, steps_per_epoch: int, epochs: int, min_lr: float, max_lr: float):
        super().__init__()
        self.total_steps = max(2, steps_per_epoch * epochs)
        self.min_lr = min_lr
        self.max_lr = max_lr
        self.step = 0
        self.values: list[float] = []

    def on_train_batch_begin(self, batch, logs=None):
        p = min(self.step / (self.total_steps - 1), 1.0)
        if p < 0.5:
            lr = self.min_lr + (self.max_lr - self.min_lr) * (p / 0.5)
        elif p < 0.9:
            lr = self.max_lr - (self.max_lr - self.min_lr) * ((p - 0.5) / 0.4)
        else:
            lr = self.min_lr * (1.0 - (p - 0.9) / 0.1) + 1e-6
        assign_learning_rate(self.model.optimizer, float(lr))
        self.values.append(float(lr))
        self.step += 1


def moving_average(values: list[float], window: int = 10) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    if len(values_array) < window:
        return values_array
    return np.convolve(values_array, np.ones(window) / window, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)
    X_train, X_valid, y_train, y_valid = make_data()

    # 1) Learning-rate range test.
    lr_model = build_model()
    steps = int(np.ceil(len(X_train) / args.batch_size))
    finder = LearningRateRangeTest(1e-5, 1.0, total_steps=steps)
    lr_model.fit(X_train, y_train, epochs=1, batch_size=args.batch_size, callbacks=[finder], verbose=0)
    smoothed = moving_average(finder.losses, window=8)

    # 2) Exponential scheduling.
    def exponential_decay(epoch: int, current_lr: float | None = None) -> float:
        return 0.02 * (0.1 ** (epoch / 15.0))

    exp_model = build_model()
    exp_model.optimizer.learning_rate.assign(0.02)
    exp_callback = tf.keras.callbacks.LearningRateScheduler(exponential_decay)
    exp_history = exp_model.fit(
        X_train, y_train, validation_data=(X_valid, y_valid),
        epochs=args.epochs, batch_size=args.batch_size, callbacks=[exp_callback], verbose=0
    )

    # 3) Performance scheduling (ReduceLROnPlateau).
    plateau_model = build_model()
    plateau_callback = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0
    )
    plateau_history = plateau_model.fit(
        X_train, y_train, validation_data=(X_valid, y_valid),
        epochs=args.epochs, batch_size=args.batch_size, callbacks=[plateau_callback], verbose=0
    )

    # 4) 1cycle-style schedule.
    cycle_model = build_model()
    cycle_callback = OneCycleCallback(steps, args.epochs, min_lr=1e-4, max_lr=0.03)
    cycle_history = cycle_model.fit(
        X_train, y_train, validation_data=(X_valid, y_valid),
        epochs=args.epochs, batch_size=args.batch_size, callbacks=[cycle_callback], verbose=0
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(finder.learning_rates, finder.losses, alpha=0.35, label="raw batch loss")
    if len(smoothed):
        x_smooth = finder.learning_rates[len(finder.learning_rates) - len(smoothed):]
        axes[0].plot(x_smooth, smoothed, linewidth=2, label="moving average")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Learning rate")
    axes[0].set_ylabel("Training loss")
    axes[0].set_title("Learning-rate range test")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(exp_history.history["val_loss"], label="exponential")
    axes[1].plot(plateau_history.history["val_loss"], label="ReduceLROnPlateau")
    axes[1].plot(cycle_history.history["val_loss"], label="1cycle-style")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation loss")
    axes[1].set_title("Learning schedule comparison")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "learning_rate_schedules.png", dpi=160)
    plt.close(fig)

    print("Learning-rate range test: inspect the plot and choose a rate below the point where loss rises sharply.")
    print("Final validation losses:")
    print(" exponential:", round(exp_history.history["val_loss"][-1], 4))
    print(" plateau:", round(plateau_history.history["val_loss"][-1], 4))
    print(" 1cycle-style:", round(cycle_history.history["val_loss"][-1], 4))
    print("Saved", args.output_dir / "learning_rate_schedules.png")


if __name__ == "__main__":
    main()
