"""Build a sequence-to-sequence dataset and train a multi-step output model."""
from common import require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
# Five features per time step; use 56 past steps to forecast next 14 steps.
N, FEATURES, SEQ_LEN, HORIZON = 2000, 5, 56, 14
rng = np.random.default_rng(42)
t = np.arange(N + SEQ_LEN + HORIZON, dtype=np.float32)
data = np.stack([np.sin(t/7), np.cos(t/15), np.sin(t/31),
                 np.sin(t/7+.3), np.cos(t/15+.2)], axis=-1)
data += rng.normal(0, .02, data.shape)

def split_inputs_targets(batch):
    return batch[:, :-HORIZON, :], batch[:, -HORIZON:, :]

ds = tf.keras.utils.timeseries_dataset_from_array(
    data=data.astype(np.float32), targets=None,
    sequence_length=SEQ_LEN + HORIZON, batch_size=32, shuffle=True, seed=42)
ds = ds.map(split_inputs_targets).prefetch(tf.data.AUTOTUNE)
for X_batch, Y_batch in ds.take(1):
    print("X batch:", X_batch.shape, "Y batch:", Y_batch.shape)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(SEQ_LEN, FEATURES)),
    tf.keras.layers.GRU(32),
    tf.keras.layers.Dense(HORIZON * FEATURES),
    tf.keras.layers.Reshape((HORIZON, FEATURES)),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()
model.fit(ds.take(40), epochs=3, verbose=2)
