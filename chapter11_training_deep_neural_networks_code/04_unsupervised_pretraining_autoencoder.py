#!/usr/bin/env python3
"""Chapter 11 lab 04: unsupervised pretraining with an autoencoder.

The autoencoder first learns a compact representation from unlabeled images.
Its encoder layers are then reused for a supervised Fashion-MNIST classifier.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--supervised-epochs", type=int, default=5)
    parser.add_argument("--train-limit", type=int, default=20000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = x_train_full[:args.train_limit].astype("float32") / 255.0
    y_train = y_train_full[:args.train_limit]
    x_test = x_test[:5000].astype("float32") / 255.0
    y_test = y_test[:5000]
    x_train_flat = x_train.reshape(-1, 784)
    x_test_flat = x_test.reshape(-1, 784)

    encoder = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(784,)),
        tf.keras.layers.Dense(256, activation="selu", kernel_initializer="lecun_normal"),
        tf.keras.layers.Dense(64, activation="selu", kernel_initializer="lecun_normal"),
    ], name="pretrained_encoder")
    decoder = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(64,)),
        tf.keras.layers.Dense(256, activation="selu", kernel_initializer="lecun_normal"),
        tf.keras.layers.Dense(784, activation="sigmoid"),
    ], name="decoder")

    autoencoder_input = tf.keras.Input(shape=(784,))
    reconstruction = decoder(encoder(autoencoder_input))
    autoencoder = tf.keras.Model(autoencoder_input, reconstruction, name="autoencoder")
    autoencoder.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    print("Unsupervised pretraining: input images are also reconstruction targets.")
    autoencoder.fit(
        x_train_flat, x_train_flat,
        validation_split=0.1,
        epochs=args.pretrain_epochs,
        batch_size=256,
        verbose=2,
    )

    # Supervised stage: attach a classifier to the pretrained encoder.
    encoder.trainable = False
    classifier_input = tf.keras.Input(shape=(784,))
    features = encoder(classifier_input)
    classifier_output = tf.keras.layers.Dense(10, activation="softmax")(features)
    classifier = tf.keras.Model(classifier_input, classifier_output, name="classifier_with_pretrained_encoder")
    classifier.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print("Supervised fine-tuning on labels...")
    classifier.fit(x_train_flat, y_train, validation_split=0.1, epochs=args.supervised_epochs, batch_size=256, verbose=2)
    print("Test metrics:", classifier.evaluate(x_test_flat, y_test, verbose=0))
    autoencoder.save(args.output_dir / "pretrained_autoencoder.keras")
    classifier.save(args.output_dir / "classifier_with_pretrained_encoder.keras")
    print("Saved models in", args.output_dir.resolve())


if __name__ == "__main__":
    main()
