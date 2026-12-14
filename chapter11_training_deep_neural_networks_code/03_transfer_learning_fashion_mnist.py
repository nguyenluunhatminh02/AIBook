#!/usr/bin/env python3
"""Chapter 11 lab 03: transfer learning by reusing lower MLP layers.

A source model is trained on all 10 Fashion-MNIST classes. A new 8-class task
(excluding labels 5 and 6) is then learned using the source model's hidden layers.
The source training split and target training split are kept separate.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

EXCLUDED_LABELS = {5, 6}  # Sandal and Shirt in Fashion MNIST's label list.


def prepare_eight_class_data(images, labels):
    keep = ~tf.reduce_any(tf.equal(labels[:, None], list(EXCLUDED_LABELS)), axis=1)
    x = tf.boolean_mask(images, keep).numpy().astype("float32") / 255.0
    y_original = tf.boolean_mask(labels, keep).numpy()
    mapping = {old: new for new, old in enumerate([0, 1, 2, 3, 4, 7, 8, 9])}
    y = tf.convert_to_tensor([mapping[int(label)] for label in y_original]).numpy()
    return x, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-epochs", type=int, default=5)
    parser.add_argument("--target-epochs", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    (x_full, y_full), _ = tf.keras.datasets.fashion_mnist.load_data()
    # First 45k examples are used for source pretraining; the rest form a separate target pool.
    x_source = x_full[:45000].astype("float32") / 255.0
    y_source = y_full[:45000]
    x_target, y_target = prepare_eight_class_data(
        tf.convert_to_tensor(x_full[45000:]), tf.convert_to_tensor(y_full[45000:])
    )

    source = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation="relu", kernel_initializer="he_normal", name="source_dense_1"),
        tf.keras.layers.Dense(128, activation="relu", kernel_initializer="he_normal", name="source_dense_2"),
        tf.keras.layers.Dense(10, activation="softmax", name="source_classifier"),
    ], name="source_fashion_mnist_model")
    source.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print("Pretraining source model on 10 classes...")
    source.fit(x_source, y_source, validation_split=0.1, epochs=args.source_epochs, batch_size=128, verbose=2)
    source.save(args.output_dir / "source_fashion_mnist.keras")

    x_train, x_valid = x_target[:-2000], x_target[-2000:]
    y_train, y_valid = y_target[:-2000], y_target[-2000:]

    reused_layers = source.layers[:-1]  # Flatten + two Dense feature layers; replace output layer.
    for layer in reused_layers:
        layer.trainable = False
    target = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)),
        *reused_layers,
        tf.keras.layers.Dense(8, activation="softmax", name="target_classifier"),
    ], name="transfer_learning_8_classes")
    target.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print("Training new classifier while reused layers are frozen...")
    target.fit(x_train, y_train, validation_data=(x_valid, y_valid), epochs=args.target_epochs, batch_size=128, verbose=2)

    # Fine-tune the upper reused layer with a smaller learning rate.
    reused_layers[-1].trainable = True
    target.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print("Fine-tuning the upper reused feature layer with a smaller learning rate...")
    target.fit(x_train, y_train, validation_data=(x_valid, y_valid), epochs=2, batch_size=128, verbose=2)
    target.save(args.output_dir / "transferred_8_class_model.keras")
    print("Saved source and transfer models in", args.output_dir.resolve())


if __name__ == "__main__":
    main()
