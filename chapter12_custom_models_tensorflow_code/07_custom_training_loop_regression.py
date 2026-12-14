"""Chapter 12 - A complete custom GradientTape training loop for regression."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


def make_data(seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(1600, 8)).astype("float32")
    coefficients = rng.normal(size=(8, 1)).astype("float32")
    y = (X @ coefficients + rng.normal(0, 0.2, (1600, 1))).astype("float32")
    order = rng.permutation(len(X))
    X, y = X[order], y[order]
    return (X[:1200], y[:1200]), (X[1200:], y[1200:])


def random_batch(X, y, batch_size, rng):
    indices = rng.integers(0, len(X), size=batch_size)
    return X[indices], y[indices]


def train_step(model, optimizer, loss_fn, X_batch, y_batch):
    with tf.GradientTape() as tape:
        predictions = model(X_batch, training=True)
        main_loss = tf.reduce_mean(loss_fn(y_batch, predictions))
        total_loss = main_loss + (tf.add_n(model.losses) if model.losses else 0.0)
    gradients = tape.gradient(total_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return total_loss, predictions


def main() -> None:
    (X_train, y_train), (X_valid, y_valid) = make_data()
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(8,)),
        tf.keras.layers.Dense(30, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.01)),
        tf.keras.layers.Dense(1, kernel_regularizer=tf.keras.regularizers.l2(0.01)),
    ])
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.03, clipnorm=1.0)
    loss_fn = tf.keras.losses.MeanSquaredError(reduction="none")
    rng = np.random.default_rng(10)
    epochs, batch_size = 8, 32
    train_loss_metric = tf.keras.metrics.Mean(name="train_loss")
    train_mae = tf.keras.metrics.MeanAbsoluteError(name="train_mae")

    steps_per_epoch = len(X_train) // batch_size
    for epoch in range(1, epochs + 1):
        train_loss_metric.reset_state()
        train_mae.reset_state()
        for step in range(steps_per_epoch):
            X_batch, y_batch = random_batch(X_train, y_train, batch_size, rng)
            loss, predictions = train_step(model, optimizer, loss_fn, X_batch, y_batch)
            train_loss_metric.update_state(loss)
            train_mae.update_state(y_batch, predictions)
        valid_predictions = model(X_valid, training=False)
        valid_loss = tf.reduce_mean(tf.square(y_valid - valid_predictions))
        valid_mae = tf.reduce_mean(tf.abs(y_valid - valid_predictions))
        print(
            f"Epoch {epoch:02d}/{epochs} - "
            f"loss: {train_loss_metric.result().numpy():.4f} - "
            f"mae: {train_mae.result().numpy():.4f} - "
            f"val_loss: {valid_loss.numpy():.4f} - val_mae: {valid_mae.numpy():.4f}"
        )

    model.save("outputs/custom_loop_regressor.keras")
    print("Saved: outputs/custom_loop_regressor.keras")


if __name__ == "__main__":
    main()
