"""Chapter 12 - Custom activation, initializer, regularizer, and constraint."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


def my_softplus(z):
    # Stable equivalent of log(1 + exp(z)).
    return tf.math.log1p(tf.exp(-tf.abs(z))) + tf.maximum(z, 0.0)


def my_glorot_initializer(shape, dtype=None):
    dtype = dtype or tf.float32
    fan_in, fan_out = shape[0], shape[1]
    stddev = tf.sqrt(2.0 / tf.cast(fan_in + fan_out, dtype))
    return tf.random.normal(shape, stddev=stddev, dtype=dtype)


def my_l1_regularizer(weights):
    return tf.reduce_sum(tf.abs(0.01 * weights))


def my_positive_weights(weights):
    return tf.maximum(weights, 0.0)


@tf.keras.utils.register_keras_serializable(package="Chapter12")
class MyL1Regularizer(tf.keras.regularizers.Regularizer):
    def __init__(self, factor=0.01):
        if factor < 0:
            raise ValueError("factor must be non-negative")
        self.factor = float(factor)

    def __call__(self, weights):
        return tf.reduce_sum(tf.abs(self.factor * weights))

    def get_config(self):
        return {"factor": self.factor}


def main() -> None:
    z = tf.constant([-100.0, -2.0, 0.0, 2.0, 100.0])
    print("Stable softplus:", my_softplus(z).numpy())

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(5,)),
        tf.keras.layers.Dense(
            16,
            activation=my_softplus,
            kernel_initializer=my_glorot_initializer,
            kernel_regularizer=MyL1Regularizer(0.001),
            kernel_constraint=my_positive_weights,
        ),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    rng = np.random.default_rng(12)
    X = rng.normal(size=(500, 5)).astype("float32")
    y = (X @ np.array([[1.0], [-2.0], [0.5], [0.2], [1.5]], dtype="float32") + 0.1).astype("float32")
    model.fit(X, y, epochs=3, batch_size=32, verbose=2)

    dense = model.layers[0]
    print("Regularization losses:", [float(loss.numpy()) for loss in model.losses])
    print("Minimum constrained kernel weight:", float(tf.reduce_min(dense.kernel).numpy()))


if __name__ == "__main__":
    main()
