"""Chapter 14 / Lab 03: a practical CNN with augmentation and dropout."""
import argparse
import tensorflow as tf


def build_model():
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomTranslation(0.08, 0.08, seed=42),
        tf.keras.layers.RandomRotation(0.04, seed=43),
        tf.keras.layers.RandomZoom(0.08, seed=44),
    ], name='data_augmentation')
    inputs = tf.keras.Input(shape=(28, 28, 1))
    x = augmentation(inputs)
    for filters in (64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
        x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(10, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--limit-train', type=int, default=0)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    (x_train_all, y_train_all), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train_all = x_train_all[..., None].astype('float32') / 255.0
    x_test = x_test[..., None].astype('float32') / 255.0
    if args.limit_train:
        x_train_all, y_train_all = x_train_all[:args.limit_train], y_train_all[:args.limit_train]
    n_valid = max(1, int(0.1 * len(x_train_all)))
    x_train, y_train = x_train_all[:-n_valid], y_train_all[:-n_valid]
    x_valid, y_valid = x_train_all[-n_valid:], y_train_all[-n_valid:]
    train = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(10_000).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    valid = tf.data.Dataset.from_tensor_slices((x_valid, y_valid)).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    test = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    model = build_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    model.fit(train, validation_data=valid, epochs=args.epochs)
    print('Test metrics:', model.evaluate(test, return_dict=True))
    model.save('outputs/fashion_mnist_cnn.keras')


if __name__ == '__main__':
    main()
