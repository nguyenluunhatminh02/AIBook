"""Sequence-to-sequence forecasting with causal 1D convolutions only."""
from common import require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
N, T, FEATURES = 900, 112, 5
rng = np.random.default_rng(7)
t = np.arange(N + T + 1, dtype=np.float32)
series = np.stack([np.sin(t/9), np.cos(t/21), np.sin(t/37),
                   np.sin(t/9+.2), np.cos(t/21+.4)], axis=-1)
series += rng.normal(0, .04, series.shape)
X = np.stack([series[i:i+T] for i in range(N)]).astype(np.float32)
Y = np.stack([series[i+1:i+T+1] for i in range(N)]).astype(np.float32)
train = tf.data.Dataset.from_tensor_slices((X[:720], Y[:720])).shuffle(720, seed=42).batch(32)
valid = tf.data.Dataset.from_tensor_slices((X[720:], Y[720:])).batch(32)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(T, FEATURES)),
    tf.keras.layers.Conv1D(64, 2, padding="causal", activation="relu", dilation_rate=1),
    tf.keras.layers.Conv1D(64, 2, padding="causal", activation="relu", dilation_rate=2),
    tf.keras.layers.Conv1D(64, 2, padding="causal", activation="relu", dilation_rate=4),
    tf.keras.layers.Conv1D(64, 2, padding="causal", activation="relu", dilation_rate=8),
    tf.keras.layers.Conv1D(FEATURES, 1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()
model.fit(train, validation_data=valid, epochs=5, verbose=2)
print("Input shape:", X[:1].shape, "Target shape:", Y[:1].shape)
