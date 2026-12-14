"""Chapter 14 / Lab 13: a small fully-convolutional detection head (shape demonstration).

The head emits per-grid-cell class scores, objectness, and normalized box values. This is
an architecture/shape lab, not a complete YOLO implementation or trained detector.
"""
import tensorflow as tf


def build_grid_head(input_shape=(256, 256, 3), n_classes=3, boxes_per_cell=2):
    inputs = tf.keras.Input(input_shape)
    x = inputs
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, strides=2, padding='same', activation='relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
    # Each cell: class distribution + per-box (objectness, cx, cy, w, h).
    channels = n_classes + boxes_per_cell * 5
    outputs = tf.keras.layers.Conv2D(channels, 1, padding='same', name='grid_predictions')(x)
    return tf.keras.Model(inputs, outputs)


def main():
    model = build_grid_head()
    model.summary()
    dummy = tf.random.uniform((2, 256, 256, 3))
    predictions = model(dummy)
    print('Grid predictions:', predictions.shape)
    print('Channels per cell = n_classes + boxes_per_cell * 5')


if __name__ == '__main__':
    main()
