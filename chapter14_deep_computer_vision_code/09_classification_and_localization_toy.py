"""Chapter 14 / Lab 09: multi-output classification + bounding-box regression.

Synthetic shapes keep the lab self-contained; box format is normalized (cx, cy, width, height).
"""
import argparse
import numpy as np
import tensorflow as tf


def make_shapes(n, seed):
    rng = np.random.default_rng(seed)
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    images = np.zeros((n, h, w, 3), np.float32)
    labels = np.zeros((n,), np.int32)
    boxes = np.zeros((n, 4), np.float32)
    for i in range(n):
        size = int(rng.integers(14, 30))
        cx = int(rng.integers(size // 2 + 2, w - size // 2 - 2))
        cy = int(rng.integers(size // 2 + 2, h - size // 2 - 2))
        cls = int(rng.integers(0, 2))  # 0=circle, 1=square
        if cls == 0:
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (size / 2) ** 2
        else:
            mask = (np.abs(xx - cx) <= size / 2) & (np.abs(yy - cy) <= size / 2)
        color = rng.uniform(0.55, 1.0, size=3)
        images[i][mask] = color
        images[i] += rng.normal(0, 0.025, size=(h, w, 3)).astype(np.float32)
        images[i] = np.clip(images[i], 0, 1)
        labels[i] = cls
        boxes[i] = [cx / w, cy / h, size / w, size / h]
    return images, {'class_output': labels, 'box_output': boxes}


def build_model():
    inputs = tf.keras.Input((64, 64, 3))
    x = inputs
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    class_output = tf.keras.layers.Dense(2, activation='softmax', name='class_output')(x)
    box_output = tf.keras.layers.Dense(4, activation='sigmoid', name='box_output')(x)
    return tf.keras.Model(inputs, [class_output, box_output])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--samples', type=int, default=3000)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    x_train, y_train = make_shapes(args.samples, 42)
    x_test, y_test = make_shapes(max(300, args.samples // 5), 43)
    model = build_model()
    model.compile(optimizer='adam',
                  loss={'class_output': 'sparse_categorical_crossentropy', 'box_output': 'mse'},
                  loss_weights={'class_output': 1.0, 'box_output': 2.0},
                  metrics={'class_output': ['accuracy'], 'box_output': ['mae']})
    model.summary()
    model.fit(x_train, y_train, validation_split=0.15, epochs=args.epochs, batch_size=64)
    print('Test metrics:', model.evaluate(x_test, y_test, return_dict=True))
    print('First prediction:', model.predict(x_test[:1], verbose=0))


if __name__ == '__main__':
    main()
