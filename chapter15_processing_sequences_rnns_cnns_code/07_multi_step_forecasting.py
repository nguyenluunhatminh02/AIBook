"""Compare recursive one-step forecasts with direct 14-step forecasts."""
from common import load_ridership, require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
df, source = load_ridership()
values = df["rail"].to_numpy(dtype=np.float32)
seq_len, horizon = 56, 14
cut = int(len(values) * .70)
mu, sigma = values[:cut].mean(), values[:cut].std() + 1e-6
z = (values - mu) / sigma

# One-step training windows.
X1 = np.stack([z[i:i+seq_len, None] for i in range(len(z)-seq_len)], axis=0)
y1 = z[seq_len:, None]
n = len(X1); a, b = int(n*.70), int(n*.85)
train1 = tf.data.Dataset.from_tensor_slices((X1[:a], y1[:a])).shuffle(10_000, seed=42).batch(32)
valid1 = tf.data.Dataset.from_tensor_slices((X1[a:b], y1[a:b])).batch(32)

one_step = tf.keras.Sequential([tf.keras.layers.Input(shape=(seq_len, 1)), tf.keras.layers.SimpleRNN(32), tf.keras.layers.Dense(1)])
one_step.compile(optimizer="adam", loss="mse")
one_step.fit(train1, validation_data=valid1, epochs=20, verbose=2,
             callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])

# Direct multi-output targets: predict all next 14 values at once.
Xs, Ys = [], []
for i in range(len(z) - seq_len - horizon + 1):
    Xs.append(z[i:i+seq_len, None]); Ys.append(z[i+seq_len:i+seq_len+horizon])
Xs, Ys = np.asarray(Xs, np.float32), np.asarray(Ys, np.float32)
n = len(Xs); a, b = int(n*.70), int(n*.85)
train14 = tf.data.Dataset.from_tensor_slices((Xs[:a], Ys[:a])).shuffle(10_000, seed=42).batch(32)
valid14 = tf.data.Dataset.from_tensor_slices((Xs[a:b], Ys[a:b])).batch(32)
direct = tf.keras.Sequential([tf.keras.layers.Input(shape=(seq_len, 1)), tf.keras.layers.SimpleRNN(32), tf.keras.layers.Dense(horizon)])
direct.compile(optimizer="adam", loss="mse", metrics=["mae"])
direct.fit(train14, validation_data=valid14, epochs=20, verbose=2,
           callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])

# Demonstrate recursive inference from the final available history window.
context = z[-seq_len:].reshape(1, seq_len, 1)
recursive = []
for _ in range(horizon):
    next_value = float(one_step(context, training=False).numpy()[0, 0])
    recursive.append(next_value)
    context = np.concatenate([context[:, 1:, :], np.array([[[next_value]]], np.float32)], axis=1)
direct_pred = direct(Xs[-1:]).numpy()[0]
print("Source:", source)
print("Recursive next 14 (original scale):", np.round(np.array(recursive)*sigma+mu, 1))
print("Direct next 14 (original scale):   ", np.round(direct_pred*sigma+mu, 1))
