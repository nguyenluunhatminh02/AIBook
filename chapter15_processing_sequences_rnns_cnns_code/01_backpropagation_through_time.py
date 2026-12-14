"""Inspect gradients through time with TensorFlow GradientTape."""
from common import require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)

# One shared scalar recurrent weight is reused at every time step.
# This makes the repeated multiplication through time easy to inspect.
for steps in (5, 20, 50):
    w = tf.Variable(0.9, dtype=tf.float32)
    x = tf.ones((steps,), dtype=tf.float32)
    with tf.GradientTape() as tape:
        h = tf.constant(1.0)
        for t in tf.range(steps):
            h = tf.tanh(w * h + 0.05 * x[t])
        loss = h
    grad = tape.gradient(loss, w)
    print(f"steps={steps:2d} final_state={float(h): .6f} dloss/dw={float(grad): .8f}")

# A small sequence-to-one recurrent model, trained with GradientTape.
X = tf.random.normal((64, 30, 1))
y = tf.reduce_mean(X[:, -5:, 0], axis=1, keepdims=True)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(30, 1)),
    tf.keras.layers.SimpleRNN(16),
    tf.keras.layers.Dense(1),
])
optimizer = tf.keras.optimizers.Adam(1e-2)
for epoch in range(3):
    with tf.GradientTape() as tape:
        pred = model(X, training=True)
        loss = tf.reduce_mean(tf.square(y - pred))
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    print(f"epoch={epoch + 1} loss={float(loss):.5f}")
