"""Categorical preprocessing with Keras lookup and encoding layers.

Covers StringLookup, IntegerLookup, Hashing, CategoryEncoding, and an
Embedding-based model for a high-cardinality feature.
Run: python 07_keras_categorical_preprocessing.py --epochs 3
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)

    cities = tf.constant([["Paris"], ["Auckland"], ["Paris"], ["San Francisco"], ["Montreal"]])
    string_lookup = tf.keras.layers.StringLookup(output_mode="int")
    string_lookup.adapt(cities)
    print("StringLookup int:", string_lookup(cities).numpy().ravel().tolist())

    string_one_hot = tf.keras.layers.StringLookup(output_mode="one_hot")
    string_one_hot.adapt(cities)
    print("StringLookup one-hot:\n", string_one_hot(cities).numpy())

    integers = tf.constant([[10], [20], [10], [30], [99]])
    integer_lookup = tf.keras.layers.IntegerLookup(output_mode="int")
    integer_lookup.adapt(integers)
    integer_ids = integer_lookup(integers)
    print("IntegerLookup:", integer_ids.numpy().ravel().tolist())

    category_encoder = tf.keras.layers.CategoryEncoding(num_tokens=4, output_mode="multi_hot")
    print("CategoryEncoding multi-hot:\n", category_encoder(tf.constant([[0, 1], [2, 2], [1, 3]])).numpy())

    hashing = tf.keras.layers.Hashing(num_bins=8)
    print("Hashing buckets:", hashing(cities).numpy().ravel().tolist())

    # A small synthetic classification task with a high-cardinality ID.
    rng = np.random.default_rng(42)
    n = 3_000
    raw_ids = rng.integers(0, 100, size=(n, 1), dtype=np.int32)
    labels = ((raw_ids[:, 0] % 7) < 3).astype(np.float32)
    ids_train, ids_valid = raw_ids[:2_400], raw_ids[2_400:]
    y_train, y_valid = labels[:2_400], labels[2_400:]

    lookup = tf.keras.layers.IntegerLookup(output_mode="int")
    lookup.adapt(ids_train)
    inputs = tf.keras.Input(shape=(1,), dtype=tf.int32, name="raw_category_id")
    indices = lookup(inputs)
    embeddings = tf.keras.layers.Embedding(input_dim=lookup.vocabulary_size(), output_dim=8)(indices)
    x = tf.keras.layers.Flatten()(embeddings)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(ids_train, y_train, validation_data=(ids_valid, y_valid), epochs=args.epochs, batch_size=32)

    path = Path("models/categorical_embedding_model.keras")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    print("Saved:", path)


if __name__ == "__main__":
    main()
