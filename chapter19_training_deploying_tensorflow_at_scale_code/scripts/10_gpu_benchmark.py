"""Lab 10 — benchmark matrix multiplication on CPU and available GPUs."""
import argparse
import time

from common import require_tensorflow


def benchmark(tf, device, size, repeats):
    with tf.device(device):
        a = tf.random.normal((size, size))
        b = tf.random.normal((size, size))
        _ = tf.matmul(a, b).numpy()  # warm-up and synchronize
        start = time.perf_counter()
        for _ in range(repeats):
            result = tf.matmul(a, b)
        _ = result.numpy()
        return time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    tf = require_tensorflow()
    devices = ["/CPU:0"] + [f"/GPU:{i}" for i, _ in enumerate(tf.config.list_physical_devices("GPU"))]
    for device in devices:
        try:
            elapsed = benchmark(tf, device, args.size, args.repeats)
            print(f"{device:8s}: {elapsed:.3f}s for {args.repeats} matmuls")
        except Exception as exc:
            print(f"{device} unavailable: {type(exc).__name__}: {exc}")
    print("Benchmark results depend on hardware, drivers, TensorFlow build, and memory bandwidth.")


if __name__ == "__main__":
    main()
