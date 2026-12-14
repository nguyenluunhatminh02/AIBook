"""Chapter 14 / Lab 04: build Inception, residual, and separable-conv blocks."""
import tensorflow as tf


def inception_module(inputs, filters):
    f1, f3_reduce, f3, f5_reduce, f5, pool_proj = filters
    branch1 = tf.keras.layers.Conv2D(f1, 1, activation='relu', padding='same')(inputs)
    branch2 = tf.keras.layers.Conv2D(f3_reduce, 1, activation='relu', padding='same')(inputs)
    branch2 = tf.keras.layers.Conv2D(f3, 3, activation='relu', padding='same')(branch2)
    branch3 = tf.keras.layers.Conv2D(f5_reduce, 1, activation='relu', padding='same')(inputs)
    branch3 = tf.keras.layers.Conv2D(f5, 5, activation='relu', padding='same')(branch3)
    branch4 = tf.keras.layers.MaxPool2D(3, strides=1, padding='same')(inputs)
    branch4 = tf.keras.layers.Conv2D(pool_proj, 1, activation='relu', padding='same')(branch4)
    return tf.keras.layers.Concatenate()([branch1, branch2, branch3, branch4])


class ResidualUnit(tf.keras.layers.Layer):
    def __init__(self, filters, strides=1, **kwargs):
        super().__init__(**kwargs)
        self.main = [
            tf.keras.layers.Conv2D(filters, 3, strides=strides, padding='same', use_bias=False, kernel_initializer='he_normal'),
            tf.keras.layers.BatchNormalization(), tf.keras.layers.Activation('relu'),
            tf.keras.layers.Conv2D(filters, 3, padding='same', use_bias=False, kernel_initializer='he_normal'),
            tf.keras.layers.BatchNormalization(),
        ]
        self.skip = []
        self.filters, self.strides = filters, strides

    def build(self, input_shape):
        in_channels = int(input_shape[-1])
        if self.strides != 1 or in_channels != self.filters:
            self.skip = [
                tf.keras.layers.Conv2D(self.filters, 1, strides=self.strides, padding='same', use_bias=False),
                tf.keras.layers.BatchNormalization(),
            ]
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = inputs
        for layer in self.main:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                x = layer(x, training=training)
            else:
                x = layer(x)
        skip = inputs
        for layer in self.skip:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                skip = layer(skip, training=training)
            else:
                skip = layer(skip)
        return tf.nn.relu(x + skip)


def squeeze_excitation(inputs, ratio=16):
    channels = int(inputs.shape[-1])
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    x = tf.keras.layers.Dense(max(1, channels // ratio), activation='relu')(x)
    x = tf.keras.layers.Dense(channels, activation='sigmoid')(x)
    x = tf.keras.layers.Reshape((1, 1, channels))(x)
    return tf.keras.layers.Multiply()([inputs, x])


def dense_connectivity_block(inputs, filters=32, layers=3):
    x = inputs
    for _ in range(layers):
        new_features = tf.keras.layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = tf.keras.layers.Concatenate()([x, new_features])
    return x


def main():
    inputs = tf.keras.Input((64, 64, 128))
    inc = inception_module(inputs, (32, 48, 64, 8, 16, 16))
    print('Inception output:', inc.shape)
    res = ResidualUnit(128)(inputs)
    print('Residual output:', res.shape)
    se = squeeze_excitation(inputs)
    print('Squeeze-and-Excitation output:', se.shape)
    dense = dense_connectivity_block(inputs)
    print('Dense-connectivity output:', dense.shape)
    sep = tf.keras.layers.SeparableConv2D(64, 3, padding='same', activation='relu')(inputs)
    reg = tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu')(inputs)
    print('SeparableConv2D output:', sep.shape, 'params:', tf.keras.Model(inputs, sep).count_params())
    print('Conv2D output:        ', reg.shape, 'params:', tf.keras.Model(inputs, reg).count_params())


if __name__ == '__main__':
    main()
