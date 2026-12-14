"""Character-level tokenization and next-character windows (no model training)."""
import argparse
import tensorflow as tf
from common import shakespeare_text, set_seeds


def make_dataset(ids, seq_length=100, batch_size=32, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(ids)
    ds = ds.window(seq_length + 1, shift=1, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(seq_length + 1))
    if shuffle:
        ds = ds.shuffle(100_000, seed=42)
    ds = ds.batch(batch_size)
    return ds.map(lambda w: (w[:, :-1], w[:, 1:])).prefetch(tf.data.AUTOTUNE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-length", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--show", type=int, default=2)
    args = p.parse_args()
    set_seeds()
    corpus = shakespeare_text()
    vectorizer = tf.keras.layers.TextVectorization(split="character", standardize="lower")
    vectorizer.adapt([corpus])
    ids = tf.cast(vectorizer([corpus])[0] - 2, tf.int32)
    vocab = vectorizer.get_vocabulary()[2:]
    print(f"Corpus characters: {len(ids):,}; vocabulary size: {len(vocab)}")
    print("Vocabulary sample:", vocab[:20])
    for x, y in make_dataset(ids, args.seq_length, args.batch_size).take(args.show):
        print("X shape:", x.shape, "y shape:", y.shape)
        print("X sample:", "".join(vocab[i] for i in x[0].numpy()))
        print("Y sample:", "".join(vocab[i] for i in y[0].numpy()))


if __name__ == "__main__":
    main()
