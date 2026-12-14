"""Chapter 13 — tf.data fundamentals.

Demonstrates Dataset creation and common transformations. No external dataset is
required. Run: python 00_tf_data_api_basics.py
"""
from __future__ import annotations

import tensorflow as tf


def main() -> None:
    tf.random.set_seed(42)

    print("TensorFlow:", tf.__version__)

    # Dataset from a tensor: one element per row along axis 0.
    values = tf.range(10)
    dataset = tf.data.Dataset.from_tensor_slices(values)
    print("from_tensor_slices:", [int(x.numpy()) for x in dataset])

    # map(), filter(), take(), and enumerate().
    transformed = (
        dataset
        .map(lambda x: x * 10)
        .filter(lambda x: x % 20 == 0)
        .take(3)
    )
    print("map + filter + take:", [int(x.numpy()) for x in transformed])

    print("enumerate:")
    for index, item in dataset.enumerate():
        print(int(index.numpy()), int(item.numpy()))

    # Shuffle only the training data. A finite buffer makes shuffling possible
    # without loading an arbitrarily large dataset into memory.
    shuffled_batches = dataset.shuffle(
        buffer_size=10, seed=42, reshuffle_each_iteration=True
    ).batch(4, drop_remainder=False)
    print("shuffled batches:")
    for batch in shuffled_batches:
        print(batch.numpy().tolist())

    # repeat() repeats the stream; take() is used here to keep the demo finite.
    repeated = dataset.repeat(2).take(13)
    print("repeat(2).take(13):", [int(x.numpy()) for x in repeated])

    # padded_batch() handles variable-length tensors.
    variable_length = tf.data.Dataset.from_generator(
        lambda: iter([[1, 2], [3, 4, 5, 6], [7]]),
        output_signature=tf.TensorSpec(shape=(None,), dtype=tf.int32),
    )
    print("padded_batch:")
    for batch in variable_length.padded_batch(
        2, padded_shapes=[None], padding_values=tf.constant(0, tf.int32)
    ):
        print(batch.numpy().tolist())

    # cache() is useful only when the cached dataset fits the chosen storage.
    # prefetch() overlaps input preparation with model execution.
    efficient = (
        tf.data.Dataset.range(100)
        .map(lambda x: x * x, num_parallel_calls=tf.data.AUTOTUNE)
        .cache()
        .shuffle(100, seed=42)
        .batch(16)
        .prefetch(tf.data.AUTOTUNE)
    )
    print("efficient pipeline batch shapes:", [tuple(b.shape) for b in efficient])

    # zip() combines two streams element by element.
    paired = tf.data.Dataset.zip((tf.data.Dataset.range(3), tf.data.Dataset.range(10, 13)))
    print("zip:", [(int(a.numpy()), int(b.numpy())) for a, b in paired])


if __name__ == "__main__":
    main()
