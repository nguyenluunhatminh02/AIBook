"""Input-pipeline performance patterns: parallel map, cache, and prefetch.

The timings depend on CPU, storage, and TensorFlow build; use them as a
profiling exercise, not as a guaranteed benchmark.
Run: python 02_tf_data_performance_patterns.py --items 200000
"""
from __future__ import annotations

import argparse
import time
import tensorflow as tf


def cpu_transform(x: tf.Tensor) -> tf.Tensor:
    # A deliberately non-trivial vectorized operation for pipeline comparison.
    x = tf.cast(x, tf.float32)
    return tf.reduce_sum(tf.sin(x + tf.range(128, dtype=tf.float32)))


def consume(dataset: tf.data.Dataset) -> float:
    start = time.perf_counter()
    total = 0.0
    for batch in dataset:
        total += float(tf.reduce_sum(batch).numpy())
    elapsed = time.perf_counter() - start
    print(f"  checksum={total:.3f}; elapsed={elapsed:.3f}s")
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=100_000)
    args = parser.parse_args()

    base = tf.data.Dataset.range(args.items)
    configs = {
        "sequential map + batch": base.map(cpu_transform).batch(256),
        "parallel map + batch": base.map(
            cpu_transform, num_parallel_calls=tf.data.AUTOTUNE
        ).batch(256),
        "parallel map + batch + prefetch": base.map(
            cpu_transform, num_parallel_calls=tf.data.AUTOTUNE
        ).batch(256).prefetch(tf.data.AUTOTUNE),
    }

    for name, ds in configs.items():
        print(name)
        consume(ds)

    print("\nExperiment: add cache() after expensive deterministic preprocessing")
    cached = base.map(cpu_transform, num_parallel_calls=tf.data.AUTOTUNE).cache().batch(256)
    print("first pass:")
    consume(cached)
    print("second pass:")
    consume(cached)
    print("\nInterpretation: caching trades storage for less repeated input work;\n"
          "prefetch overlaps input preparation with model computation. Profile before tuning.")


if __name__ == "__main__":
    main()
