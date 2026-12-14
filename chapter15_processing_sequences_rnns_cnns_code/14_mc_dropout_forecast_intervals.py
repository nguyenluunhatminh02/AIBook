"""Use recurrent dropout + repeated training=True inference for forecast uncertainty."""
from common import require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
rng = np.random.default_rng(42)
N, T = 1200, 56
t = np.arange(N + T + 1, dtype=np.float32)
series = (np.sin(t / 9) + .35 * np.sin(t / 27) + rng.normal(0, .08, len(t))).astype(np.float32)
X = np.stack([series[i:i+T, None] for i in range(N)])
y = series[T:T+N, None]
train = tf.data.Dataset.from_tensor_slices((X[:900], y[:900])).shuffle(900, seed=42).batch(32)
valid = tf.data.Dataset.from_tensor_slices((X[900:], y[900:])).batch(32)
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(T, 1)),
    tf.keras.layers.LSTM(32, recurrent_dropout=0.15, dropout=0.1),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.fit(train, validation_data=valid, epochs=8, verbose=2,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

last_window = tf.constant(X[-1:])
samples = np.stack([model(last_window, training=True).numpy().ravel() for _ in range(100)], axis=0)
print("100 stochastic forecasts:")
print("mean:", float(samples.mean()), "std:", float(samples.std()))
print("approx 95% interval:", float(np.quantile(samples, .025)), "to", float(np.quantile(samples, .975)))
