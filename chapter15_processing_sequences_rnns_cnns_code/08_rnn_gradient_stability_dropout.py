"""RNN regularization: gradient clipping, dropout and recurrent_dropout."""
from common import require_tensorflow
import numpy as np

tf = require_tensorflow()
tf.random.set_seed(42)
# A toy sequence classification problem.
X = tf.random.normal((512, 80, 3))
y = tf.cast(tf.reduce_mean(X[:, -10:, 0], axis=1) > 0, tf.int32)[:, None]
train = tf.data.Dataset.from_tensor_slices((X[:400], y[:400])).shuffle(400, seed=42).batch(32)
valid = tf.data.Dataset.from_tensor_slices((X[400:], y[400:])).batch(32)

configs = {
    "simple_rnn_clipped": tf.keras.Sequential([
        tf.keras.layers.Input(shape=(80, 3)),
        tf.keras.layers.SimpleRNN(32, dropout=0.1, recurrent_dropout=0.1),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ]),
    "lstm_clipped": tf.keras.Sequential([
        tf.keras.layers.Input(shape=(80, 3)),
        tf.keras.layers.LSTM(32, dropout=0.1, recurrent_dropout=0.1),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ]),
}
for name, model in configs.items():
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    print("\n", name)
    model.fit(train, validation_data=valid, epochs=4, verbose=2)
    print("Gradient clipping:", optimizer.get_config().get("clipnorm"))
