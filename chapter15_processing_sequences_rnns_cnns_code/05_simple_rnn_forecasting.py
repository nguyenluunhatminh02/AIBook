"""Univariate forecasting with a SimpleRNN layer."""
from common import load_ridership, make_windows, require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
df, source = load_ridership()
values = df["rail"].to_numpy(dtype=np.float32)
seq_length = 56
n_train = int(len(values) * .70)
mu, sigma = values[:n_train].mean(), values[:n_train].std() + 1e-6
scaled = (values - mu) / sigma
X, y = make_windows(scaled, seq_length, 1)
n = len(X); a, b = int(n*.70), int(n*.85)
train_ds = tf.data.Dataset.from_tensor_slices((X[:a], y[:a, 0])).shuffle(10_000, seed=42).batch(32).prefetch(tf.data.AUTOTUNE)
valid_ds = tf.data.Dataset.from_tensor_slices((X[a:b], y[a:b, 0])).batch(32).prefetch(tf.data.AUTOTUNE)
test_ds = tf.data.Dataset.from_tensor_slices((X[b:], y[b:, 0])).batch(32)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(None, 1)),
    tf.keras.layers.SimpleRNN(32),
    tf.keras.layers.Dense(1),
])
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=tf.keras.losses.Huber(), metrics=["mae"])
model.summary()
model.fit(train_ds, validation_data=valid_ds, epochs=60,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_mae", patience=10, restore_best_weights=True)], verbose=2)
loss, mae = model.evaluate(test_ds, verbose=0)
print("Source:", source, "test MAE:", round(float(mae * sigma), 2), "passengers")
