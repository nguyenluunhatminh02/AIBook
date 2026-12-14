"""Forecast next-step ridership with a Dense baseline and chronological split."""
from common import load_ridership, make_windows, require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
df, source = load_ridership()
values = df["rail"].to_numpy(dtype=np.float32)
# Scale using training-period statistics only.
seq_length = 56
cut1, cut2 = int(len(values) * .70), int(len(values) * .85)
mu, sigma = values[:cut1].mean(), values[:cut1].std() + 1e-6
scaled = (values - mu) / sigma
X, y = make_windows(scaled, seq_length, horizon=1)
# Preserve time ordering of windows.
n = len(X); a, b = int(n * .70), int(n * .85)
train_ds = tf.data.Dataset.from_tensor_slices((X[:a], y[:a, 0])).shuffle(10_000, seed=42).batch(32).prefetch(tf.data.AUTOTUNE)
valid_ds = tf.data.Dataset.from_tensor_slices((X[a:b], y[a:b, 0])).batch(32).prefetch(tf.data.AUTOTUNE)
test_ds = tf.data.Dataset.from_tensor_slices((X[b:], y[b:, 0])).batch(32)

model = tf.keras.Sequential([tf.keras.layers.Input(shape=(seq_length, 1)),
                             tf.keras.layers.Flatten(), tf.keras.layers.Dense(1)])
model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.02, momentum=0.9),
              loss=tf.keras.losses.Huber(), metrics=["mae"])
callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_mae", patience=12, restore_best_weights=True)]
model.fit(train_ds, validation_data=valid_ds, epochs=100, callbacks=callbacks, verbose=2)
loss, mae = model.evaluate(test_ds, verbose=0)
print("Source:", source, "test scaled MAE:", round(float(mae), 4))
print("Test MAE in passenger units (approx):", round(float(mae * sigma), 2))
