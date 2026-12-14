"""Chapter 12 - Wrap a custom training epoch in @tf.function."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


def make_dataset(n=2048, seed=11):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype("float32")
    y = (X[:, :1] * 1.7 - X[:, 1:2] * 0.8 + rng.normal(0, 0.1, (n, 1))).astype("float32")
    return tf.data.Dataset.from_tensor_slices((X, y)).shuffle(n, seed=seed).batch(64).prefetch(tf.data.AUTOTUNE)


@tf.function
def train_one_epoch(model, optimizer, loss_fn, train_dataset):
    mean_loss = tf.keras.metrics.Mean()
    for X_batch, y_batch in train_dataset:
        with tf.GradientTape() as tape:
            predictions = model(X_batch, training=True)
            main_loss = tf.reduce_mean(loss_fn(y_batch, predictions))
            total_loss = main_loss + (tf.add_n(model.losses) if model.losses else 0.0)
        gradients = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        mean_loss.update_state(total_loss)
    return mean_loss.result()


def main() -> None:
    train_ds = make_dataset()
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(6,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.03)
    loss_fn = tf.keras.losses.MeanSquaredError(reduction="none")
    for epoch in range(1, 6):
        loss = train_one_epoch(model, optimizer, loss_fn, train_ds)
        print(f"Epoch {epoch}/5 - loss={loss.numpy():.4f}")
    model.save("outputs/tf_function_epoch_model.keras")
    print("Tracing count:", train_one_epoch.experimental_get_tracing_count())


if __name__ == "__main__":
    main()
