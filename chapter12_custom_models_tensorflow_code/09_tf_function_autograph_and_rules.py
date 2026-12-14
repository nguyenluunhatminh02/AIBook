"""Chapter 12 - tf.function, tracing, AutoGraph, and graph rules."""
from __future__ import annotations

import tensorflow as tf


@tf.function(input_signature=[tf.TensorSpec(shape=[None], dtype=tf.float32)])
def cube(x):
    return x**3


@tf.function
def add_10_static(x):
    # Python range is executed during tracing and unrolled in this example.
    for _ in range(10):
        x += 1
    return x


@tf.function
def add_n_dynamic(x, n):
    # tf.range lets AutoGraph represent the loop in the graph.
    for _ in tf.range(n):
        x += 1
    return x


class Counter:
    def __init__(self):
        self.value = tf.Variable(0)

    @tf.function
    def increment(self, amount=1):
        return self.value.assign_add(amount)


def main() -> None:
    print("cube:", cube(tf.constant([2.0, 3.0])).numpy())
    print("cube with another vector shape:", cube(tf.constant([1.0, 2.0, 3.0])).numpy())
    print("Tracing count:", cube.experimental_get_tracing_count())

    print("Static range:", add_10_static(tf.constant(0)).numpy())
    print("Dynamic tf.range:", add_n_dynamic(tf.constant(0), tf.constant(10)).numpy())
    graph = add_n_dynamic.get_concrete_function(tf.constant(0), tf.constant(10)).graph
    print("Graph contains While op:", any(op.type in ("While", "StatelessWhile") for op in graph.get_operations()))

    counter = Counter()
    print("Counter calls:", counter.increment().numpy(), counter.increment(2).numpy())

    # External Python/NumPy side effects execute during tracing, not on every graph execution.
    # Prefer TensorFlow operations (e.g., tf.random.uniform) inside tf.function.
    @tf.function
    def random_tensor():
        return tf.random.uniform(shape=())

    print("TensorFlow random values:", random_tensor().numpy(), random_tensor().numpy())

    try:
        generated_source = tf.autograph.to_code(add_n_dynamic.python_function)
        print("\nAutoGraph generated source (first 30 lines):")
        print("\n".join(generated_source.splitlines()[:30]))
    except (OSError, TypeError, ValueError) as exc:
        print("AutoGraph source inspection unavailable:", exc)


if __name__ == "__main__":
    main()
