"""Compare SimpleRNN, LSTM and GRU on a synthetic long-range sequence task."""
from common import require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
rng = np.random.default_rng(42)
# The target depends on an early signal that must be retained across many steps.
N, T = 1200, 80
X = rng.normal(0, 0.15, size=(N, T, 1)).astype(np.float32)
marker = rng.integers(0, 2, size=N).astype(np.float32)
X[:, 0, 0] = np.where(marker == 1, 1.0, -1.0)
y = marker.astype(np.float32)[:, None]
X_train, X_valid = X[:1000], X[1000:]
y_train, y_valid = y[:1000], y[1000:]

for layer_cls in (tf.keras.layers.SimpleRNN, tf.keras.layers.LSTM, tf.keras.layers.GRU):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(T, 1)), layer_cls(32),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    print(f"\nTraining {layer_cls.__name__}")
    model.fit(X_train, y_train, validation_data=(X_valid, y_valid), epochs=8, batch_size=32, verbose=2)
