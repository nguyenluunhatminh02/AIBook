"""Compare deep SimpleRNN and multivariate bus+rail forecasting."""
from common import load_ridership, require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
df, source = load_ridership()
features = df[["bus", "rail"]].to_numpy(dtype=np.float32)
cut = int(len(features) * .70)
mean = features[:cut].mean(axis=0); std = features[:cut].std(axis=0) + 1e-6
z = (features - mean) / std
seq_len = 56
# Build sliding windows: X has 56 days x 2 features; y is next day's bus+rail.
X = np.stack([z[i:i+seq_len] for i in range(len(z)-seq_len)], axis=0)
y = z[seq_len:]
n = len(X); a, b = int(n*.70), int(n*.85)
train = tf.data.Dataset.from_tensor_slices((X[:a], y[:a])).shuffle(10_000, seed=42).batch(32).prefetch(tf.data.AUTOTUNE)
valid = tf.data.Dataset.from_tensor_slices((X[a:b], y[a:b])).batch(32).prefetch(tf.data.AUTOTUNE)
test = tf.data.Dataset.from_tensor_slices((X[b:], y[b:])).batch(32)

models = {
    "deep_rnn": tf.keras.Sequential([
        tf.keras.layers.Input(shape=(seq_len, 2)),
        tf.keras.layers.SimpleRNN(32, return_sequences=True),
        tf.keras.layers.SimpleRNN(32, return_sequences=True),
        tf.keras.layers.SimpleRNN(32),
        tf.keras.layers.Dense(2),
    ]),
    "single_rnn": tf.keras.Sequential([
        tf.keras.layers.Input(shape=(seq_len, 2)),
        tf.keras.layers.SimpleRNN(32), tf.keras.layers.Dense(2),
    ]),
}
for name, model in models.items():
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    print(f"\nTraining {name}; source={source}")
    model.fit(train, validation_data=valid, epochs=20,
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)], verbose=2)
    loss, mae = model.evaluate(test, verbose=0)
    print(f"{name}: scaled test MAE={float(mae):.4f}; approximate bus/rail passenger MAE={float(mae * std.mean()):,.1f}")
