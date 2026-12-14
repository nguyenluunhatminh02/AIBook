"""End-to-end exercise: Fashion-MNIST -> sharded TFRecords -> tf.data -> Keras.

Each Example contains a serialized image tensor and an integer label. The
training pipeline parses records, normalizes images in a Keras layer, and
uses parallel reads, shuffle, batch, and prefetch.

Run: python 11_fashion_mnist_to_tfrecord_pipeline.py --epochs 5 --shards 8
"""
from __future__ import annotations

import argparse
from pathlib import Path
import math
import tensorflow as tf


def bytes_feature(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def int64_feature(value: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def serialize_example(image: tf.Tensor, label: int) -> bytes:
    image_bytes = tf.io.serialize_tensor(image).numpy()
    example = tf.train.Example(features=tf.train.Features(feature={
        "image": bytes_feature(image_bytes),
        "label": int64_feature(int(label)),
    }))
    return example.SerializeToString()


def write_shards(images, labels, output_dir: Path, split: str, n_shards: int) -> list[Path]:
    split_dir = output_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    n_examples = len(images)
    for shard in range(n_shards):
        start = shard * n_examples // n_shards
        end = (shard + 1) * n_examples // n_shards
        path = split_dir / f"{split}-{shard:03d}-of-{n_shards:03d}.tfrecord"
        with tf.io.TFRecordWriter(str(path)) as writer:
            for index in range(start, end):
                writer.write(serialize_example(images[index], labels[index]))
        paths.append(path)
    return paths


def build_dataset(file_pattern: str, batch_size: int, training: bool) -> tf.data.Dataset:
    files = tf.data.Dataset.list_files(file_pattern, shuffle=training, seed=42)
    dataset = tf.data.TFRecordDataset(files, num_parallel_reads=tf.data.AUTOTUNE)
    feature_spec = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "label": tf.io.FixedLenFeature([], tf.int64),
    }

    def parse(serialized):
        example = tf.io.parse_single_example(serialized, feature_spec)
        image = tf.io.parse_tensor(example["image"], out_type=tf.uint8)
        image = tf.ensure_shape(image, (28, 28))
        label = tf.cast(example["label"], tf.int32)
        return image, label

    dataset = dataset.map(parse, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(10_000, seed=42, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fashion_mnist_tfrecord"))
    args = parser.parse_args()
    if args.shards < 1:
        raise SystemExit("--shards must be >= 1")

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    # Reserve 5,000 examples for validation; shuffle reproducibly before splitting.
    permutation = tf.random.shuffle(tf.range(len(x_train)), seed=42).numpy()
    x_train, y_train = x_train[permutation], y_train[permutation]
    x_valid, y_valid = x_train[-5_000:], y_train[-5_000:]
    x_train, y_train = x_train[:-5_000], y_train[:-5_000]

    print("Writing TFRecord shards...")
    write_shards(x_train, y_train, args.data_dir, "train", args.shards)
    write_shards(x_valid, y_valid, args.data_dir, "valid", max(1, min(args.shards, 4)))
    write_shards(x_test, y_test, args.data_dir, "test", max(1, min(args.shards, 4)))

    train_ds = build_dataset(str(args.data_dir / "train" / "*.tfrecord"), args.batch_size, True)
    valid_ds = build_dataset(str(args.data_dir / "valid" / "*.tfrecord"), args.batch_size, False)
    test_ds = build_dataset(str(args.data_dir / "test" / "*.tfrecord"), args.batch_size, False)

    normalization = tf.keras.layers.Rescaling(1.0 / 255.0)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28), dtype=tf.uint8),
        normalization,
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="nadam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    log_dir = Path("logs/fashion_mnist_tfrecord")
    log_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [tf.keras.callbacks.TensorBoard(log_dir=str(log_dir), histogram_freq=0)]
    model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs, callbacks=callbacks)
    print("Test metrics:", model.evaluate(test_ds, return_dict=True))

    model_path = Path("models/fashion_mnist_tfrecord.keras")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print("Saved model:", model_path)
    print("TensorBoard log directory:", log_dir)


if __name__ == "__main__":
    main()
