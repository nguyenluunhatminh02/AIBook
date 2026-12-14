"""Lab 00 — inspect TensorFlow, CPU/GPU devices, and GPU memory configuration."""
from common import print_device_summary, require_tensorflow


def main():
    tf = require_tensorflow()
    print_device_summary()
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Enabled memory growth: {gpu.name}")
        except RuntimeError as exc:
            print("Memory growth must be configured before GPU initialization:", exc)
    print("Logical GPUs:", tf.config.list_logical_devices("GPU"))
    with tf.device("/CPU:0"):
        a = tf.random.uniform((512, 512))
        b = tf.random.uniform((512, 512))
        c = tf.matmul(a, b)
    print("CPU matmul shape:", c.shape)


if __name__ == "__main__":
    main()
