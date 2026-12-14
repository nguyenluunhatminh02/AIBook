"""Implement the book's Layer-Normalized SimpleRNN cell pattern."""
from common import require_tensorflow

tf = require_tensorflow()

class LNSimpleRNNCell(tf.keras.layers.Layer):
    def __init__(self, units, activation="tanh", **kwargs):
        super().__init__(**kwargs)
        self.state_size = units
        self.output_size = units
        self.simple_rnn_cell = tf.keras.layers.SimpleRNNCell(units, activation=None)
        self.layer_norm = tf.keras.layers.LayerNormalization()
        self.activation = tf.keras.activations.get(activation)

    def call(self, inputs, states, training=None):
        outputs, _new_states = self.simple_rnn_cell(inputs, states, training=training)
        normalized = self.activation(self.layer_norm(outputs))
        return normalized, [normalized]


# Toy sequence-to-sequence regression, matching the CTA-style [batch, time, features] shape.
tf.random.set_seed(42)
X = tf.random.normal((256, 56, 5))
y = tf.reduce_mean(X[:, -14:, :], axis=-1, keepdims=True)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(56, 5)),
    tf.keras.layers.RNN(LNSimpleRNNCell(32), return_sequences=True),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()
model.fit(X, y, epochs=3, batch_size=32, validation_split=0.2, verbose=2)
