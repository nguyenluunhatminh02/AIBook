"""Chapter 12 - Subclassed models and losses based on model internals."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="Chapter12")
class ReconstructingRegressor(tf.keras.Model):
    def __init__(self, output_dim=1, hidden_units=30, reconstruction_weight=0.05, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = int(output_dim)
        self.hidden_units = int(hidden_units)
        self.reconstruction_weight = float(reconstruction_weight)
        self.hidden_layers = [
            tf.keras.layers.Dense(hidden_units, activation="relu", kernel_initializer="he_normal")
            for _ in range(5)
        ]
        self.output_layer = tf.keras.layers.Dense(output_dim)
        self.reconstruction_error = tf.keras.metrics.Mean(name="reconstruction_error")
        self.reconstruction_layer = None

    def build(self, input_shape):
        n_inputs = int(input_shape[-1])
        self.reconstruction_layer = tf.keras.layers.Dense(n_inputs, name="reconstruction")
        super().build(input_shape)

    def call(self, inputs, training=False):
        hidden = inputs
        for layer in self.hidden_layers:
            hidden = layer(hidden)
        reconstruction = self.reconstruction_layer(hidden)
        recon_error = tf.reduce_mean(tf.square(reconstruction - inputs))
        self.add_loss(self.reconstruction_weight * recon_error)
        if training:
            self.reconstruction_error.update_state(recon_error)
        return self.output_layer(hidden)

    @property
    def metrics(self):
        return [self.reconstruction_error]

    def get_config(self):
        return {
            **super().get_config(),
            "output_dim": self.output_dim,
            "hidden_units": self.hidden_units,
            "reconstruction_weight": self.reconstruction_weight,
        }


def main() -> None:
    rng = np.random.default_rng(12)
    X = rng.normal(size=(1200, 8)).astype("float32")
    coefficients = rng.normal(size=(8, 1)).astype("float32")
    y = (X @ coefficients + rng.normal(0, 0.15, (1200, 1))).astype("float32")

    model = ReconstructingRegressor(output_dim=1, hidden_units=24)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.fit(X, y, validation_split=0.2, epochs=4, batch_size=32, verbose=2)
    print("Tracked reconstruction metric:", float(model.reconstruction_error.result().numpy()))
    print("Current internal losses:", [float(value.numpy()) for value in model.losses])
    model.save("outputs/reconstructing_regressor.keras")
    restored = tf.keras.models.load_model("outputs/reconstructing_regressor.keras")
    print("Restored prediction shape:", restored(X[:5]).shape)


if __name__ == "__main__":
    main()
