"""TFRecord basics, reading raw records, and GZIP compression.

TFRecord stores a sequence of binary records; the payload can be arbitrary
bytes, although serialized tf.train.Example messages are common.
Run: python 03_tfrecord_raw_and_compression.py
"""
from __future__ import annotations

from pathlib import Path
import tensorflow as tf


def write_records(path: Path, compression: str | None = None) -> None:
    options = tf.io.TFRecordOptions(compression_type=compression) if compression else None
    with tf.io.TFRecordWriter(str(path), options=options) as writer:
        for i in range(5):
            writer.write(f"record-{i}: hello TensorFlow".encode("utf-8"))


def read_records(path: Path, compression: str | None = None) -> None:
    dataset = tf.data.TFRecordDataset([str(path)], compression_type=compression or "")
    for record in dataset:
        print(record.numpy().decode("utf-8"))


def main() -> None:
    output = Path("data/tfrecord_demo")
    output.mkdir(parents=True, exist_ok=True)

    plain_path = output / "plain.tfrecord"
    gzip_path = output / "compressed.tfrecord.gz"
    write_records(plain_path)
    write_records(gzip_path, compression="GZIP")

    print("Uncompressed TFRecord:")
    read_records(plain_path)
    print("\nGZIP-compressed TFRecord:")
    read_records(gzip_path, compression="GZIP")
    print("\nFile sizes:", plain_path.stat().st_size, gzip_path.stat().st_size)


if __name__ == "__main__":
    main()
