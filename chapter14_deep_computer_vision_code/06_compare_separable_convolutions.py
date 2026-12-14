"""Chapter 14 / Lab 06: compare parameter counts of Conv2D and SeparableConv2D."""
import tensorflow as tf


def main():
    shape = (None, 128, 128, 128)
    regular = tf.keras.layers.Conv2D(256, 3, padding='same')
    separable = tf.keras.layers.SeparableConv2D(256, 3, padding='same')
    regular.build(shape); separable.build(shape)
    print(f'Conv2D parameters:          {regular.count_params():,}')
    print(f'SeparableConv2D parameters: {separable.count_params():,}')
    print(f'Parameter ratio:            {regular.count_params() / separable.count_params():.2f}x')


if __name__ == '__main__':
    main()
