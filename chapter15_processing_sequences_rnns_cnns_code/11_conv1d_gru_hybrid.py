"""A 1D convolution downsamples a long sequence before a GRU.

The Conv1D uses kernel=4, stride=2, valid padding: a length-112 input
becomes length 55. The targets are aligned with the book's 3::2 slicing.
"""
from common import require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
N, T, FEATURES = 1000, 112, 5
rng = np.random.default_rng(42)
t = np.arange(N + 2 * T, dtype=np.float32)
series = np.stack([np.sin(t/8), np.cos(t/17), np.sin(t/31),
                   np.sin(t/8 + .3)*.5, np.cos(t/17 + .2)*.5], axis=-1)
series += rng.normal(0, .03, series.shape)
X = np.stack([series[i:i+T] for i in range(N)]).astype(np.float32)
Y = np.stack([series[i+T:i+2*T] for i in range(N)]).astype(np.float32)
# Output length of Conv1D(valid, kernel=4, stride=2) is 55.
Y_ds = Y[:, 3::2, :]
assert X.shape[1] == 112 and Y_ds.shape[1] == 55, (X.shape, Y_ds.shape)
train = tf.data.Dataset.from_tensor_slices((X[:800], Y_ds[:800])).shuffle(800, seed=42).batch(32)
valid = tf.data.Dataset.from_tensor_slices((X[800:], Y_ds[800:])).batch(32)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(T, FEATURES)),
    tf.keras.layers.Conv1D(32, kernel_size=4, strides=2, activation="relu"),
    tf.keras.layers.GRU(32, return_sequences=True),
    tf.keras.layers.Dense(FEATURES),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()
model.fit(train, validation_data=valid, epochs=5, verbose=2)
print("Input shape:", X[:1].shape, "Target shape:", Y_ds[:1].shape)
