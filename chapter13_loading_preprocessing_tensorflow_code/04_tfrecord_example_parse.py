"""Serialize and parse tf.train.Example messages in TFRecord files.

Covers FixedLenFeature, VarLenFeature, batched parsing, and tensor payloads.
Run: python 04_tfrecord_example_parse.py
"""
from __future__ import annotations

from pathlib import Path
import tensorflow as tf


def bytes_feature(values: list[bytes]) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))


def int64_feature(values: list[int]) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def make_example(index: int) -> bytes:
    features = {
        "name": bytes_feature([f"contact-{index}".encode("utf-8")]),
        "id": int64_feature([index]),
        "emails": bytes_feature([f"person{index}@example.com".encode(), b"second@example.com"]),
    }
    example = tf.train.Example(features=tf.train.Features(feature=features))
    return example.SerializeToString()


def main() -> None:
    output = Path("data/tfrecord_demo")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "contacts.tfrecord"

    with tf.io.TFRecordWriter(str(path)) as writer:
        for index in range(5):
            writer.write(make_example(index))

    feature_spec = {
        "name": tf.io.FixedLenFeature([], tf.string, default_value=b""),
        "id": tf.io.FixedLenFeature([], tf.int64, default_value=0),
        "emails": tf.io.VarLenFeature(tf.string),
    }

    def parse_one(serialized: tf.Tensor) -> dict[str, tf.Tensor]:
        parsed = tf.io.parse_single_example(serialized, feature_spec)
        parsed["emails_dense"] = tf.sparse.to_dense(parsed.pop("emails"), default_value=b"")
        return parsed

    dataset = tf.data.TFRecordDataset([str(path)]).map(parse_one)
    print("Parse one Example at a time:")
    for item in dataset:
        print({key: value.numpy() for key, value in item.items()})

    def parse_batch(serialized_batch: tf.Tensor) -> dict[str, tf.Tensor]:
        parsed = tf.io.parse_example(serialized_batch, feature_spec)
        parsed["emails_dense"] = tf.sparse.to_dense(parsed.pop("emails"), default_value=b"")
        return parsed

    print("\nParse a batch:")
    batch_ds = tf.data.TFRecordDataset([str(path)]).batch(2).map(parse_batch)
    for batch in batch_ds:
        print({key: value.numpy() for key, value in batch.items()})

    # A BytesList can also hold a serialized tensor, not just text.
    tensor = tf.reshape(tf.range(12, dtype=tf.int32), (3, 4))
    serialized_tensor = tf.io.serialize_tensor(tensor)
    restored = tf.io.parse_tensor(serialized_tensor, out_type=tf.int32)
    print("\nTensor round trip:", restored.numpy())


if __name__ == "__main__":
    main()
