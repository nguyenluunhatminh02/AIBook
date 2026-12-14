"""A simplified WaveNet with causal Conv1D and exponentially growing dilation."""
from common import require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
N, T, FEATURES = 1200, 256, 5
rng = np.random.default_rng(42)
t = np.arange(N + T + 1, dtype=np.float32)
series = np.stack([np.sin(t/5), np.cos(t/13), np.sin(t/27), np.sin(t/5+.4), np.cos(t/13+.2)], axis=-1)
series += rng.normal(0, .03, series.shape)
X = np.stack([series[i:i+T] for i in range(N)]).astype(np.float32)
Y = np.stack([series[i+1:i+T+1] for i in range(N)]).astype(np.float32)
train = tf.data.Dataset.from_tensor_slices((X[:960], Y[:960])).shuffle(960, seed=42).batch(32)
valid = tf.data.Dataset.from_tensor_slices((X[960:], Y[960:])).batch(32)

model = tf.keras.Sequential([tf.keras.layers.Input(shape=(None, FEATURES))])
for rate in (1, 2, 4, 8) * 2:
    model.add(tf.keras.layers.Conv1D(filters=32, kernel_size=2, padding="causal",
                                     activation="relu", dilation_rate=rate))
model.add(tf.keras.layers.Conv1D(filters=FEATURES, kernel_size=1))
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()
model.fit(train, validation_data=valid, epochs=5, verbose=2)
print("Causal stack receptive-field span (kernel=2, rates 1,2,4,8 repeated):",
      1 + sum((2 - 1) * r for r in (1, 2, 4, 8) * 2), "time steps")
