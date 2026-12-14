"""Lab 11 — compare MirroredStrategy and CentralStorageStrategy on one host."""
import argparse
import time

from common import build_mnist_model, load_mnist, require_tensorflow, seed_everything


def choose_strategy(tf, name):
    if name == "mirrored":
        return tf.distribute.MirroredStrategy()
    if name == "central_storage":
        cls = getattr(tf.distribute, "CentralStorageStrategy", None)
        if cls is None:
            cls = getattr(tf.distribute.experimental, "CentralStorageStrategy", None)
        if cls is None:
            raise RuntimeError("CentralStorageStrategy is not available in this TensorFlow build.")
        return cls()
    return tf.distribute.get_strategy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["default", "mirrored", "central_storage"], default="mirrored")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--sample-size", type=int, default=12000)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    tf = require_tensorflow()
    seed_everything(42)
    strategy = choose_strategy(tf, args.strategy)
    print("Strategy:", type(strategy).__name__)
    print("Replicas:", strategy.num_replicas_in_sync)
    (x_train, y_train), (x_test, y_test) = load_mnist(args.sample_size)
    # Keep the global batch divisible by the number of replicas.
    batch_size = args.batch_size
    replicas = max(1, strategy.num_replicas_in_sync)
    batch_size = ((batch_size + replicas - 1) // replicas) * replicas
    with strategy.scope():
        model = build_mnist_model()
    start = time.perf_counter()
    model.fit(x_train, y_train, epochs=args.epochs, batch_size=batch_size,
              validation_split=0.1, verbose=2)
    elapsed = time.perf_counter() - start
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Elapsed: {elapsed:.2f}s | Test accuracy: {accuracy:.4f} | Loss: {loss:.4f}")


if __name__ == "__main__":
    main()
