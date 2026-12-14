"""Stateful character GRU. Consecutive, non-overlapping windows; batch size 1."""
import argparse
import tensorflow as tf
from common import shakespeare_text, set_seeds


def stateful_dataset(ids, length):
    ds = tf.data.Dataset.from_tensor_slices(ids)
    ds = ds.window(length + 1, shift=length, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(length + 1))
    ds = ds.batch(1)
    return ds.map(lambda w: (w[:, :-1], w[:, 1:])).prefetch(tf.data.AUTOTUNE)


class ResetAtEpochStart(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self.model.reset_states()
    def on_test_begin(self, logs=None):
        self.model.reset_states()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seq-length", type=int, default=100)
    p.add_argument("--limit-chars", type=int, default=180000)
    p.add_argument("--units", type=int, default=128)
    args = p.parse_args()
    set_seeds()
    text = shakespeare_text()
    vec = tf.keras.layers.TextVectorization(split="character", standardize="lower")
    vec.adapt([text])
    ids = tf.cast(vec([text])[0] - 2, tf.int32)
    if args.limit_chars:
        ids = ids[:args.limit_chars]
    split = int(len(ids) * 0.9)
    train_ds = stateful_dataset(ids[:split], args.seq_length)
    valid_ds = stateful_dataset(ids[split:], args.seq_length)
    n_tokens = vec.vocabulary_size() - 2
    model = tf.keras.Sequential([
        tf.keras.layers.Input(batch_shape=(1, None), dtype=tf.int32),
        tf.keras.layers.Embedding(n_tokens, 32),
        tf.keras.layers.GRU(args.units, return_sequences=True, stateful=True),
        tf.keras.layers.Dense(n_tokens)
    ])
    model.compile(optimizer="nadam", loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["sparse_categorical_accuracy"])
    model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs, callbacks=[ResetAtEpochStart()])
    model.reset_states()
    model.save("outputs/char_rnn_stateful.keras")
    print("Saved outputs/char_rnn_stateful.keras")


if __name__ == "__main__":
    main()
