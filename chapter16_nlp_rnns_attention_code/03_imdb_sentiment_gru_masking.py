"""IMDb sentiment classifier with TextVectorization, Embedding(mask_zero), and GRU."""
import argparse
import tensorflow as tf
import tensorflow_datasets as tfds
from common import set_seeds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--embed-size", type=int, default=128)
    p.add_argument("--limit-train", type=int, default=0, help="0 means full dataset")
    args = p.parse_args()
    set_seeds()
    (train_raw, valid_raw), info = tfds.load(
        "imdb_reviews", split=["train[:90%]", "train[90%:]"], as_supervised=True,
        with_info=True, shuffle_files=True
    )
    test_raw = tfds.load("imdb_reviews", split="test", as_supervised=True)
    if args.limit_train:
        train_raw = train_raw.take(args.limit_train)
        valid_raw = valid_raw.take(max(1, args.limit_train // 5))
    vectorizer = tf.keras.layers.TextVectorization(max_tokens=args.vocab_size, output_mode="int")
    vectorizer.adapt(train_raw.map(lambda text, label: text).batch(256))

    def prepare(ds, shuffle=False):
        if shuffle:
            ds = ds.shuffle(20000, seed=42)
        ds = ds.batch(args.batch_size)
        return ds.prefetch(tf.data.AUTOTUNE)

    train_ds = prepare(train_raw, True)
    valid_ds = prepare(valid_raw)
    test_ds = prepare(test_raw)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(), dtype=tf.string),
        vectorizer,
        tf.keras.layers.Embedding(args.vocab_size, args.embed_size, mask_zero=True),
        tf.keras.layers.Bidirectional(tf.keras.layers.GRU(64)),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer="nadam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs)
    print("Test:", model.evaluate(test_ds, return_dict=True))
    model.save("outputs/imdb_gru_masking.keras")


if __name__ == "__main__":
    main()
