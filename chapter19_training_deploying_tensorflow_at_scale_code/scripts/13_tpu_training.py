"""Lab 13 — TPU strategy training template for Colab or Google Cloud TPU."""
from common import build_mnist_model, load_mnist, require_tensorflow, seed_everything


def main():
    tf = require_tensorflow()
    try:
        resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
        tf.tpu.experimental.initialize_tpu_system(resolver)
        strategy = tf.distribute.TPUStrategy(resolver)
    except Exception as exc:
        raise SystemExit(
            "No accessible TPU was found. Use a TPU-enabled Colab/Google Cloud runtime. "
            f"Details: {type(exc).__name__}: {exc}"
        ) from exc
    seed_everything(42)
    (x_train, y_train), (x_test, y_test) = load_mnist(sample_size=12000)
    global_batch_size = 128 * strategy.num_replicas_in_sync
    with strategy.scope():
        model = build_mnist_model()
    model.fit(x_train, y_train, batch_size=global_batch_size, epochs=3,
              validation_data=(x_test, y_test), verbose=2)
    print("TPU replicas:", strategy.num_replicas_in_sync)


if __name__ == "__main__":
    main()
