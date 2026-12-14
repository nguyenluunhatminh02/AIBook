"""Chapter 12 - A quick tour of TensorFlow: tensors, variables, and data structures."""
from __future__ import annotations

import tensorflow as tf


def main() -> None:
    print("TensorFlow:", tf.__version__)
    print("Physical devices:", tf.config.list_physical_devices())

    # Tensors: immutable, multidimensional arrays.
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32)
    b = tf.constant([[10.0], [20.0]], dtype=tf.float32)
    print("\nTensor a:\n", a)
    print("shape:", a.shape, "dtype:", a.dtype, "rank:", tf.rank(a).numpy())
    print("broadcasting a + b:\n", (a + b).numpy())
    print("matrix product:\n", tf.matmul(a, tf.transpose(a)).numpy())
    print("reduce_sum:", tf.reduce_sum(a).numpy())
    print("reshape:", tf.reshape(a, [-1]).numpy())

    # Variables are mutable; use assign methods to update them.
    weight = tf.Variable([[0.2], [0.8]], dtype=tf.float32, name="weight")
    print("\nVariable before:", weight.numpy())
    weight.assign_add([[0.1], [-0.1]])
    print("Variable after assign_add:", weight.numpy())

    # SparseTensor stores only non-zero entries.
    sparse = tf.sparse.SparseTensor(
        indices=[[0, 1], [2, 0]], values=[3.0, 5.0], dense_shape=[3, 2]
    )
    print("\nSparse tensor -> dense:\n", tf.sparse.to_dense(sparse).numpy())

    # RaggedTensor represents rows with different lengths.
    ragged = tf.ragged.constant([[1, 2], [3, 4, 5], [6]])
    print("Ragged tensor:", ragged)
    print("Ragged row lengths:", ragged.row_lengths().numpy())

    # String tensors contain byte strings; Unicode is encoded as UTF-8.
    words = tf.constant(["TensorFlow", "café"])
    print("\nString tensor:", words.numpy())
    print("UTF-8 character lengths:", tf.strings.length(words, unit="UTF8_CHAR").numpy())

    # TensorArray is a dynamic array of tensors, useful inside TensorFlow graphs.
    array = tf.TensorArray(dtype=tf.int32, size=3)
    for i, value in enumerate([10, 20, 30]):
        array = array.write(i, value)
    print("TensorArray stack:", array.stack().numpy())

    # Sets are represented by tensors; values are sorted in the result.
    set_a = tf.constant([[1, 2, 3]], dtype=tf.int32)
    set_b = tf.constant([[2, 3, 4]], dtype=tf.int32)
    union = tf.sets.union(set_a, set_b)
    print("Set union:", tf.sparse.to_dense(union).numpy())

    # NumPy interoperability: .numpy() copies eager tensors to NumPy arrays.
    print("\nNumPy conversion:", a.numpy())


if __name__ == "__main__":
    main()
