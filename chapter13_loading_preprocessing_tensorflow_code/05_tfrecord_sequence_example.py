"""SequenceExample: context fields plus a variable-length feature sequence.

Useful for structured sequence data such as documents made of sentences.
Run: python 05_tfrecord_sequence_example.py
"""
from __future__ import annotations

from pathlib import Path
import tensorflow as tf


def bytes_feature(values: list[bytes]) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=values))


def int64_feature(values: list[int]) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=values))


def main() -> None:
    output = Path("data/tfrecord_demo")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "sequences.tfrecord"

    examples = [
        (101, "document A", [b"first sentence", b"second sentence"]),
        (102, "document B", [b"another opening", b"middle", b"ending"]),
    ]
    with tf.io.TFRecordWriter(str(path)) as writer:
        for doc_id, title, sentences in examples:
            context = tf.train.Features(feature={
                "document_id": int64_feature([doc_id]),
                "title": bytes_feature([title.encode("utf-8")]),
            })
            feature_list = tf.train.FeatureList(
                feature=[bytes_feature([sentence]) for sentence in sentences]
            )
            sequence = tf.train.SequenceExample(
                context=context,
                feature_lists=tf.train.FeatureLists(feature_list={"sentences": feature_list}),
            )
            writer.write(sequence.SerializeToString())

    context_spec = {
        "document_id": tf.io.FixedLenFeature([], tf.int64),
        "title": tf.io.FixedLenFeature([], tf.string),
    }
    sequence_spec = {
        "sentences": tf.io.FixedLenSequenceFeature([], dtype=tf.string),
    }

    def parse(serialized: tf.Tensor):
        return tf.io.parse_single_sequence_example(
            serialized,
            context_features=context_spec,
            sequence_features=sequence_spec,
        )

    for context, sequence in tf.data.TFRecordDataset([str(path)]).map(parse):
        print("context:", {k: v.numpy() for k, v in context.items()})
        print("sentences:", sequence["sentences"].numpy())


if __name__ == "__main__":
    main()
