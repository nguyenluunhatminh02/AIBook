"""Chapter 12 - Building custom Keras layers."""
from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="Chapter12")
class MyDense(tf.keras.layers.Layer):
    def __init__(self, units, activation=None, **kwargs):
        super().__init__(**kwargs)
        if units <= 0:
            raise ValueError("units must be positive")
        self.units = int(units)
        self.activation = tf.keras.activations.get(activation)

    def build(self, input_shape):
        self.kernel = self.add_weight(
            name="kernel",
            shape=(int(input_shape[-1]), self.units),
            initializer="glorot_normal",
            trainable=True,
        )
        self.bias = self.add_weight(
            name="bias", shape=(self.units,), initializer="zeros", trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        outputs = tf.matmul(inputs, self.kernel) + self.bias
        return self.activation(outputs) if self.activation is not None else outputs

    def get_config(self):
        return {
            **super().get_config(),
            "units": self.units,
            "activation": tf.keras.activations.serialize(self.activation),
        }


@tf.keras.utils.register_keras_serializable(package="Chapter12")
class MyLayerNorm(tf.keras.layers.Layer):
    def __init__(self, epsilon=1e-3, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = float(epsilon)

    def build(self, input_shape):
        feature_dim = int(input_shape[-1])
        self.alpha = self.add_weight(name="alpha", shape=(feature_dim,), initializer="ones")
        self.beta = self.add_weight(name="beta", shape=(feature_dim,), initializer="zeros")
        super().build(input_shape)

    def call(self, inputs):
        mean, variance = tf.nn.moments(inputs, axes=[-1], keepdims=True)
        normalized = (inputs - mean) / tf.sqrt(variance + self.epsilon)
        return self.alpha * normalized + self.beta

    def get_config(self):
        return {**super().get_config(), "epsilon": self.epsilon}


class MyMultiOutputLayer(tf.keras.layers.Layer):
    """Small example: accept two inputs and return three outputs."""
    def call(self, inputs):
        x1, x2 = inputs
        safe_x2 = tf.where(tf.abs(x2) < 1e-6, tf.ones_like(x2) * 1e-6, x2)
        return x1 + x2, x1 * x2, x1 / safe_x2


def main() -> None:
    x = tf.random.normal((8, 5), seed=42)
    custom_dense = MyDense(7, activation="relu")
    output = custom_dense(x)
    print("MyDense output shape:", output.shape)
    print("MyDense parameters:", custom_dense.count_params())

    custom_norm = MyLayerNorm()
    reference_norm = tf.keras.layers.LayerNormalization(epsilon=1e-3)
    custom_output = custom_norm(x)
    reference_output = reference_norm(x)
    print("Custom LayerNorm shape:", custom_output.shape)
    print("LayerNorm difference before copying weights:", float(tf.reduce_mean(tf.abs(custom_output - reference_output)).numpy()))
    # Align parameters to compare implementations directly.
    reference_norm.set_weights(custom_norm.get_weights())
    reference_output = reference_norm(x)
    print("LayerNorm max abs difference after copying weights:", float(tf.reduce_max(tf.abs(custom_output - reference_output)).numpy()))

    multi = MyMultiOutputLayer()
    a, b, c = multi((tf.constant([[2.0]]), tf.constant([[4.0]])))
    print("Multi-output layer:", a.numpy(), b.numpy(), c.numpy())

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(5,)),
        MyDense(16, activation="relu"),
        MyLayerNorm(),
        MyDense(1),
    ])
    model.summary()
    model.save("outputs/custom_layers.keras")
    restored = tf.keras.models.load_model("outputs/custom_layers.keras")
    print("Restored output shape:", restored(x).shape)


if __name__ == "__main__":
    main()
