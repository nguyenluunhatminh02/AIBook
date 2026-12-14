"""Chapter 14 / Lab 02: a LeNet-5-style CNN for MNIST."""
import argparse
import tensorflow as tf


def build_model():
    inputs = tf.keras.Input(shape=(32, 32, 1))
    x = tf.keras.layers.Conv2D(6, 5, activation='tanh')(inputs)
    x = tf.keras.layers.AveragePooling2D(pool_size=2, strides=2)(x)
    x = tf.keras.layers.Conv2D(16, 5, activation='tanh')(x)
    x = tf.keras.layers.AveragePooling2D(pool_size=2, strides=2)(x)
    x = tf.keras.layers.Conv2D(120, 5, activation='tanh')(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(84, activation='tanh')(x)
    outputs = tf.keras.layers.Dense(10, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs, name='lenet5_style')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--limit-train', type=int, default=0, help='0 = full training set')
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = tf.image.resize(x_train[..., None], (32, 32)).numpy() / 255.0
    x_test = tf.image.resize(x_test[..., None], (32, 32)).numpy() / 255.0
    if args.limit_train:
        x_train, y_train = x_train[:args.limit_train], y_train[:args.limit_train]
    model = build_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    model.fit(x_train, y_train, validation_split=0.1, epochs=args.epochs, batch_size=args.batch_size)
    print('Test metrics:', model.evaluate(x_test, y_test, return_dict=True))
    model.save('outputs/lenet5_mnist.keras')


if __name__ == '__main__':
    main()
