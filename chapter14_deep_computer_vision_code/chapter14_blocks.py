"""Reusable custom CNN blocks for Chapter 14 labs."""
import tensorflow as tf


def default_conv2d(filters, kernel_size=3, strides=1):
    return tf.keras.layers.Conv2D(
        filters, kernel_size, strides=strides, padding='same',
        kernel_initializer='he_normal', use_bias=False
    )


class ResidualUnit(tf.keras.layers.Layer):
    def __init__(self, filters, strides=1, **kwargs):
        super().__init__(**kwargs)
        self.filters, self.strides = filters, strides
        self.conv1 = default_conv2d(filters, strides=strides)
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.conv2 = default_conv2d(filters)
        self.bn2 = tf.keras.layers.BatchNormalization()
        self.skip_conv = None
        self.skip_bn = None

    def build(self, input_shape):
        if self.strides != 1 or int(input_shape[-1]) != self.filters:
            self.skip_conv = default_conv2d(self.filters, kernel_size=1, strides=self.strides)
            self.skip_bn = tf.keras.layers.BatchNormalization()
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = tf.nn.relu(x)
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        shortcut = inputs
        if self.skip_conv is not None:
            shortcut = self.skip_conv(shortcut)
            shortcut = self.skip_bn(shortcut, training=training)
        return tf.nn.relu(x + shortcut)
