"""Chapter 14 / Lab 11: replace a dense layer with an equivalent convolution."""
import tensorflow as tf


def main():
    tf.keras.utils.set_random_seed(42)
    batch_size, height, width, channels, units = 2, 7, 7, 4, 10
    features = tf.random.normal((batch_size, height, width, channels))
    dense = tf.keras.layers.Dense(units)
    flat = tf.keras.layers.Flatten()(features)
    dense_output = dense(flat)

    conv = tf.keras.layers.Conv2D(units, kernel_size=(height, width), padding='valid')
    conv.build((None, height, width, channels))
    dense_kernel, dense_bias = dense.get_weights()
    conv_kernel = dense_kernel.reshape(height, width, channels, units)
    conv.set_weights([conv_kernel, dense_bias])
    conv_output = conv(features)
    print('Dense output shape:', dense_output.shape)
    print('Conv output shape: ', conv_output.shape)
    print('Max absolute difference:', tf.reduce_max(tf.abs(dense_output - conv_output[:, 0, 0, :])).numpy())

    # For a larger feature map, the same convolution slides and produces a grid.
    larger = tf.random.normal((1, 14, 14, channels))
    grid = conv(larger)
    print('Larger feature map -> FCN grid:', grid.shape)


if __name__ == '__main__':
    main()
