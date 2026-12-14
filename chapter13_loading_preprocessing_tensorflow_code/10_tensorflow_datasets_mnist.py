"""Load MNIST through TensorFlow Datasets (TFDS) and train a small model.

Requires: tensorflow-datasets. The dataset is downloaded on first run.
Run: python 10_tensorflow_datasets_mnist.py --epochs 5
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise SystemExit("Install optional dependency: pip install tensorflow-datasets") from exc

    (train_raw, valid_raw, test_raw), info = tfds.load(
        "mnist",
        split=["train[:90%]", "train[90%:]", "test"],
        as_supervised=True,
        with_info=True,
    )
    print("Dataset:", info.name)
    print("Train examples:", info.splits["train"].num_examples)

    def preprocess(image: tf.Tensor, label: tf.Tensor):
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    train_ds = (
        train_raw
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(10_000, seed=42)
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    valid_ds = (
        valid_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(args.batch_size).cache().prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        test_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(args.batch_size).cache().prefetch(tf.data.AUTOTUNE)
    )

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="nadam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs)
    print("Test metrics:", model.evaluate(test_ds, return_dict=True))

    path = Path("models/tfds_mnist.keras")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    print("Saved:", path)


if __name__ == "__main__":
    main()
