"""Chapter 14 / Lab 12: a tiny FCN with transpose-convolution upsampling and skip features.

Trains on generated geometric masks so the lab needs no external image dataset.
"""
import argparse
import numpy as np
import tensorflow as tf


def make_data(n, size=64, seed=42):
    rng = np.random.default_rng(seed)
    images = np.zeros((n, size, size, 3), np.float32)
    masks = np.zeros((n, size, size), np.int32)
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        x0, y0 = rng.integers(8, 35, size=2)
        side = int(rng.integers(12, 26))
        circle = (xx - (x0 + side // 2)) ** 2 + (yy - (y0 + side // 2)) ** 2 <= (side / 2) ** 2
        square = (xx >= x0) & (xx < min(size, x0 + side)) & (yy >= y0) & (yy < min(size, y0 + side))
        mask = circle if i % 2 == 0 else square
        masks[i][mask] = 1
        images[i] += rng.normal(0, 0.025, images[i].shape).astype(np.float32)
        images[i][mask] = rng.uniform(0.5, 1.0, size=3)
    return np.clip(images, 0, 1), masks


def build_model():
    inputs = tf.keras.Input((64, 64, 3))
    c1 = tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu')(inputs)
    p1 = tf.keras.layers.MaxPool2D()(c1)
    c2 = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')(p1)
    p2 = tf.keras.layers.MaxPool2D()(c2)
    bottleneck = tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu')(p2)
    up = tf.keras.layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(bottleneck)
    up = tf.keras.layers.Concatenate()([up, c2])
    up = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')(up)
    up = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')(up)
    up = tf.keras.layers.Concatenate()([up, c1])
    up = tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu')(up)
    outputs = tf.keras.layers.Conv2D(2, 1, activation='softmax')(up)
    return tf.keras.Model(inputs, outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--samples', type=int, default=1200)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    x_train, y_train = make_data(args.samples, seed=42)
    x_test, y_test = make_data(max(200, args.samples // 5), seed=43)
    model = build_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    model.fit(x_train, y_train, validation_split=0.1, epochs=args.epochs, batch_size=32)
    print('Test metrics:', model.evaluate(x_test, y_test, return_dict=True))
    model.save('outputs/mini_fcn_segmentation.keras')


if __name__ == '__main__':
    main()
