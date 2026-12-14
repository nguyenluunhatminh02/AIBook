"""Chapter 12 - Custom loop with separate optimizers for Wide and Deep paths."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


class WideAndDeepRegressor(tf.keras.Model):
    def __init__(self, hidden_units=24, **kwargs):
        super().__init__(**kwargs)
        self.wide_layer = tf.keras.layers.Dense(1, name="wide_output")
        self.deep_hidden1 = tf.keras.layers.Dense(hidden_units, activation="relu", name="deep_hidden1")
        self.deep_hidden2 = tf.keras.layers.Dense(hidden_units, activation="relu", name="deep_hidden2")
        self.deep_output = tf.keras.layers.Dense(1, name="deep_output")

    def call(self, inputs, training=False):
        x_wide, x_deep = inputs
        wide_prediction = self.wide_layer(x_wide)
        hidden = self.deep_hidden1(x_deep)
        hidden = self.deep_hidden2(hidden)
        deep_prediction = self.deep_output(hidden)
        return wide_prediction + deep_prediction


def main() -> None:
    rng = np.random.default_rng(42)
    n = 1800
    X = rng.normal(size=(n, 10)).astype("float32")
    y = (1.5 * X[:, :1] - 0.8 * X[:, 1:2] + np.sin(X[:, 2:3]) + 0.25 * X[:, 3:4] + rng.normal(0, 0.15, (n, 1))).astype("float32")
    X_wide, X_deep = X[:, :4], X[:, 2:]
    split = 1400
    xw_train, xd_train, y_train = X_wide[:split], X_deep[:split], y[:split]
    xw_valid, xd_valid, y_valid = X_wide[split:], X_deep[split:], y[split:]

    model = WideAndDeepRegressor()
    _ = model((xw_train[:1], xd_train[:1]))  # Build variables before collecting them.
    wide_optimizer = tf.keras.optimizers.SGD(learning_rate=0.02)
    deep_optimizer = tf.keras.optimizers.Adam(learning_rate=0.005)
    loss_fn = tf.keras.losses.MeanSquaredError()

    wide_variables = model.wide_layer.trainable_variables
    deep_variables = (
        model.deep_hidden1.trainable_variables
        + model.deep_hidden2.trainable_variables
        + model.deep_output.trainable_variables
    )

    batch_size, epochs = 32, 8
    steps = len(y_train) // batch_size
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y_train))
        losses = []
        for start in range(0, steps * batch_size, batch_size):
            idx = order[start:start + batch_size]
            xb_wide = tf.convert_to_tensor(xw_train[idx])
            xb_deep = tf.convert_to_tensor(xd_train[idx])
            yb = tf.convert_to_tensor(y_train[idx])
            with tf.GradientTape(persistent=True) as tape:
                prediction = model((xb_wide, xb_deep), training=True)
                loss = loss_fn(yb, prediction)
            wide_grads = tape.gradient(loss, wide_variables)
            deep_grads = tape.gradient(loss, deep_variables)
            del tape
            wide_optimizer.apply_gradients(zip(wide_grads, wide_variables))
            deep_optimizer.apply_gradients(zip(deep_grads, deep_variables))
            losses.append(float(loss.numpy()))

        val_pred = model((xw_valid, xd_valid), training=False)
        val_mae = tf.reduce_mean(tf.abs(y_valid - val_pred))
        print(f"Epoch {epoch}/{epochs} - train_mse={np.mean(losses):.4f} - val_mae={val_mae.numpy():.4f}")

    model.save_weights("outputs/wide_deep_two_optimizers.weights.h5")
    print("Saved weights: outputs/wide_deep_two_optimizers.weights.h5")


if __name__ == "__main__":
    main()
