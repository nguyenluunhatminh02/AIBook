"""Chapter 14 / Lab 05: construct a ResNet-34-style model from residual units."""
import argparse
import tensorflow as tf
from chapter14_blocks import ResidualUnit, default_conv2d


def build_resnet34(input_shape=(224, 224, 3), n_classes=10):
    model = tf.keras.Sequential(name='resnet34_style')
    model.add(tf.keras.Input(shape=input_shape))
    model.add(default_conv2d(64, kernel_size=7, strides=2))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Activation('relu'))
    model.add(tf.keras.layers.MaxPool2D(pool_size=3, strides=2, padding='same'))
    previous = 64
    for filters, repeats in ((64, 3), (128, 4), (256, 6), (512, 3)):
        for index in range(repeats):
            stride = 1 if index == 0 and filters == previous else (2 if index == 0 else 1)
            model.add(ResidualUnit(filters, strides=stride))
        previous = filters
    model.add(tf.keras.layers.GlobalAveragePooling2D())
    model.add(tf.keras.layers.Dense(n_classes, activation='softmax'))
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--classes', type=int, default=10)
    parser.add_argument('--image-size', type=int, default=128)
    args = parser.parse_args()
    model = build_resnet34((args.image_size, args.image_size, 3), args.classes)
    model.summary()
    print('Total parameters:', f'{model.count_params():,}')


if __name__ == '__main__':
    main()
