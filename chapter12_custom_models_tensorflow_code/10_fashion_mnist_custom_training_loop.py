"""Chapter 12 exercise-style lab - custom training loop on Fashion MNIST.

Downloads Fashion MNIST through tf.keras.datasets on first run.
Use --epochs and --batch-size to control runtime.
"""
from __future__ import annotations

import argparse
import tensorflow as tf


def build_model():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(300, activation="relu"),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(10),  # logits
    ])


def loss_for_batch(loss_fn, y_true, logits, model):
    main_loss = tf.reduce_mean(loss_fn(y_true, logits))
    if model.losses:
        return main_loss + tf.add_n(model.losses)
    return main_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit-train", type=int, default=0, help="Optional small subset for a quick smoke run")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    (X_full, y_full), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    X_train, y_train = X_full[:-5000], y_full[:-5000]
    X_valid, y_valid = X_full[-5000:], y_full[-5000:]
    X_train = X_train.astype("float32") / 255.0
    X_valid = X_valid.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    if args.limit_train > 0:
        X_train, y_train = X_train[:args.limit_train], y_train[:args.limit_train]

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(min(len(X_train), 10000), seed=42)
        .batch(args.batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    valid_ds = tf.data.Dataset.from_tensor_slices((X_valid, y_valid)).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    model = build_model()
    optimizer = tf.keras.optimizers.Nadam(learning_rate=0.001)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")
    train_loss = tf.keras.metrics.Mean(name="train_loss")
    train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name="train_accuracy")
    valid_loss = tf.keras.metrics.Mean(name="valid_loss")
    valid_accuracy = tf.keras.metrics.SparseCategoricalAccuracy(name="valid_accuracy")

    for epoch in range(1, args.epochs + 1):
        train_loss.reset_state()
        train_accuracy.reset_state()
        for step, (X_batch, y_batch) in enumerate(train_ds, start=1):
            with tf.GradientTape() as tape:
                logits = model(X_batch, training=True)
                loss = loss_for_batch(loss_fn, y_batch, logits, model)
            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
            train_loss.update_state(loss)
            train_accuracy.update_state(y_batch, logits)
            if step % 100 == 0:
                print(
                    f"Epoch {epoch} step {step} - "
                    f"loss={train_loss.result().numpy():.4f} "
                    f"accuracy={train_accuracy.result().numpy():.4f}"
                )

        valid_loss.reset_state()
        valid_accuracy.reset_state()
        for X_batch, y_batch in valid_ds:
            logits = model(X_batch, training=False)
            loss = tf.reduce_mean(loss_fn(y_batch, logits))
            valid_loss.update_state(loss)
            valid_accuracy.update_state(y_batch, logits)

        print(
            f"Epoch {epoch}/{args.epochs} - "
            f"train_loss={train_loss.result().numpy():.4f} "
            f"train_acc={train_accuracy.result().numpy():.4f} "
            f"val_loss={valid_loss.result().numpy():.4f} "
            f"val_acc={valid_accuracy.result().numpy():.4f}"
        )

    test_loss = tf.keras.metrics.Mean()
    test_accuracy = tf.keras.metrics.SparseCategoricalAccuracy()
    for X_batch, y_batch in test_ds:
        logits = model(X_batch, training=False)
        test_loss.update_state(tf.reduce_mean(loss_fn(y_batch, logits)))
        test_accuracy.update_state(y_batch, logits)
    print(f"Test loss={test_loss.result().numpy():.4f}, accuracy={test_accuracy.result().numpy():.4f}")
    model.save("outputs/fashion_mnist_custom_loop.keras")


if __name__ == "__main__":
    main()
