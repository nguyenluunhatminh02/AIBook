"""Keras image preprocessing layers introduced in Chapter 13.

Covers Resizing, Rescaling, CenterCrop, and training-time augmentation.
Uses synthetic images so no download is needed.
Run: python 09_keras_image_preprocessing.py
"""
from __future__ import annotations

import tensorflow as tf


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    images = tf.random.uniform((8, 96, 128, 3), minval=0, maxval=256, dtype=tf.int32)
    images = tf.cast(images, tf.float32)

    resize = tf.keras.layers.Resizing(64, 64)
    rescale = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)
    center_crop = tf.keras.layers.CenterCrop(48, 48)

    processed = center_crop(rescale(resize(images)))
    print("Input shape:", images.shape)
    print("Processed shape:", processed.shape)
    print("Processed range:", float(tf.reduce_min(processed)), float(tf.reduce_max(processed)))

    # Random augmentation layers are active during training, not inference.
    augmenter = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomContrast(0.1),
    ])
    augmented_training = augmenter(processed, training=True)
    unchanged_inference = augmenter(processed, training=False)
    print("Augmented shape:", augmented_training.shape)
    print("Inference shape:", unchanged_inference.shape)


if __name__ == "__main__":
    main()
