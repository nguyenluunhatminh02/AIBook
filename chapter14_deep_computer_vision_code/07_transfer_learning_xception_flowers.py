"""Chapter 14 / Lab 07: transfer learning and fine-tuning with Xception + TFDS flowers.

Downloads tf_flowers from TensorFlow Datasets. Internet and disk space are required.
"""
import argparse
import tensorflow as tf
import tensorflow_datasets as tfds

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


def prepare(example):
    image, label = example
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.keras.applications.xception.preprocess_input(tf.cast(image, tf.float32))
    return image, label


def make_dataset(ds, training=False):
    if training:
        ds = ds.shuffle(1000, seed=42)
    ds = ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--head-epochs', type=int, default=3)
    parser.add_argument('--fine-tune-epochs', type=int, default=5)
    parser.add_argument('--limit', type=int, default=0, help='Optional small subset for a quick smoke test')
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)

    train_raw, valid_raw, test_raw = tfds.load(
        'tf_flowers', split=['train[25%:]', 'train[10%:25%]', 'train[:10%]'],
        as_supervised=True
    )
    if args.limit:
        train_raw = train_raw.take(args.limit)
        valid_raw = valid_raw.take(max(1, args.limit // 5))
        test_raw = test_raw.take(max(1, args.limit // 5))
    train_set = make_dataset(train_raw, training=True)
    valid_set = make_dataset(valid_raw)
    test_set = make_dataset(test_raw)

    base = tf.keras.applications.Xception(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal', seed=42),
        tf.keras.layers.RandomRotation(0.05, seed=43),
        tf.keras.layers.RandomContrast(0.2, seed=44),
    ], name='augmentation')
    inputs = tf.keras.Input((224, 224, 3))
    x = augmentation(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(5, activation='softmax')(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.1, momentum=0.9),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_set, validation_data=valid_set, epochs=args.head_epochs)

    # Fine-tune only the upper portion of the pretrained feature extractor.
    base.trainable = True
    for layer in base.layers[:56]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    if args.fine_tune_epochs:
        model.fit(train_set, validation_data=valid_set, epochs=args.fine_tune_epochs)
    print('Test metrics:', model.evaluate(test_set, return_dict=True))
    model.save('outputs/xception_tf_flowers.keras')


if __name__ == '__main__':
    main()
