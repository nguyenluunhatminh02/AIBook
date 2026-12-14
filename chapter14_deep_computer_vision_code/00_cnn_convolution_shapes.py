"""Chapter 14 / Lab 00: CNN tensors, convolution shapes, and parameter counts."""
import tensorflow as tf


def main():
    tf.keras.utils.set_random_seed(42)
    images = tf.random.uniform((2, 70, 120, 3))  # NHWC: batch, height, width, channels
    print("Input:", images.shape)
    for padding in ("valid", "same"):
        for stride in (1, 2):
            layer = tf.keras.layers.Conv2D(
                filters=32, kernel_size=7, strides=stride, padding=padding,
                activation="relu", name=f"conv_{padding}_{stride}"
            )
            output = layer(images)
            print(f"padding={padding:5s}, stride={stride}: output={output.shape}, params={layer.count_params():,}")

    x = tf.random.normal((2, 28, 28, 16))
    max_pool = tf.keras.layers.MaxPool2D(pool_size=2, strides=2)
    avg_pool = tf.keras.layers.AveragePooling2D(pool_size=2, strides=2)
    print("MaxPool:", max_pool(x).shape)
    print("AvgPool:", avg_pool(x).shape)

    # Conv2D parameters = (kh * kw * input_channels + bias) * output_channels.
    kh, kw, in_channels, out_channels = 3, 3, 16, 32
    manual = (kh * kw * in_channels + 1) * out_channels
    layer = tf.keras.layers.Conv2D(out_channels, (kh, kw), input_shape=(None, None, in_channels))
    layer.build((None, None, None, in_channels))
    print("Manual Conv2D parameter count:", manual)
    print("Keras parameter count:         ", layer.count_params())


if __name__ == "__main__":
    main()
