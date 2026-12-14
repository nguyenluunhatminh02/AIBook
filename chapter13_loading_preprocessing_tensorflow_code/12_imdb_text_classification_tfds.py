"""IMDB sentiment classification with tf.data, TextVectorization, and Embedding.

Loads the Large Movie Review Dataset through TFDS. The mean embedding is
scaled by sqrt(number_of_tokens), matching the chapter exercise's idea.
Requires: tensorflow-datasets.
Run: python 12_imdb_text_classification_tfds.py --epochs 5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="Chapter13")
class ScaledMeanEmbedding(tf.keras.layers.Layer):
    def call(self, inputs):
        embeddings, token_ids = inputs
        mask = tf.cast(tf.not_equal(token_ids, 0), embeddings.dtype)
        mask = tf.expand_dims(mask, axis=-1)
        summed = tf.reduce_sum(embeddings * mask, axis=1)
        lengths = tf.reduce_sum(mask, axis=1)
        mean = summed / tf.maximum(lengths, 1.0)
        return mean * tf.sqrt(lengths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=20_000)
    parser.add_argument("--sequence-length", type=int, default=300)
    args = parser.parse_args()

    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise SystemExit("Install optional dependency: pip install tensorflow-datasets") from exc

    train_raw, valid_raw, test_raw = tfds.load(
        "imdb_reviews",
        split=["train[:80%]", "train[80%:]", "test"],
        as_supervised=True,
    )

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=args.max_tokens,
        output_mode="int",
        output_sequence_length=args.sequence_length,
    )
    # Learn vocabulary only from the training split.
    text_only = train_raw.map(lambda text, label: text)
    vectorizer.adapt(text_only.batch(256))
    vocab_size = len(vectorizer.get_vocabulary())
    print("Vocabulary size:", vocab_size)

    def vectorize(text_batch, label_batch):
        # TextVectorization consumes a batch of strings (rank-1), so batch
        # the raw examples before applying this map.
        return vectorizer(text_batch), label_batch

    def prepare(ds, training: bool):
        if training:
            ds = ds.shuffle(20_000, seed=42)
        ds = ds.batch(args.batch_size)
        ds = ds.map(vectorize, num_parallel_calls=tf.data.AUTOTUNE)
        return ds.prefetch(tf.data.AUTOTUNE)

    train_ds = prepare(train_raw, True)
    valid_ds = prepare(valid_raw, False)
    test_ds = prepare(test_raw, False)

    tokens = tf.keras.Input(shape=(args.sequence_length,), dtype=tf.int64, name="token_ids")
    x = tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True)(tokens)
    x = ScaledMeanEmbedding()([x, tokens])
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    classifier = tf.keras.Model(tokens, output)
    classifier.compile(optimizer="nadam", loss="binary_crossentropy", metrics=["accuracy"])
    classifier.fit(train_ds, validation_data=valid_ds, epochs=args.epochs)
    print("Test metrics:", classifier.evaluate(test_ds, return_dict=True))

    # Save the classifier separately from the vectorizer; the exported model
    # accepts token IDs. Keep the vectorizer vocabulary for deployment parity.
    model_dir = Path("models/imdb_text_classifier")
    model_dir.mkdir(parents=True, exist_ok=True)
    classifier.save(model_dir / "classifier.keras")
    vectorizer_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(), dtype=tf.string),
        vectorizer,
    ])
    vectorizer_model.save(model_dir / "text_vectorizer.keras")
    print("Saved artifacts to:", model_dir)


if __name__ == "__main__":
    main()
