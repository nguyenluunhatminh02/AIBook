"""A compact Vision Transformer on Fashion-MNIST; included because the chapter surveys ViT."""
import argparse
import tensorflow as tf
from common import set_seeds


class Patches(tf.keras.layers.Layer):
    def __init__(self, patch_size): super().__init__(); self.patch_size = patch_size
    def call(self, images):
        patches = tf.image.extract_patches(images=images, sizes=[1, self.patch_size, self.patch_size, 1],
                                           strides=[1, self.patch_size, self.patch_size, 1],
                                           rates=[1, 1, 1, 1], padding="VALID")
        shape = tf.shape(patches)
        return tf.reshape(patches, [shape[0], shape[1] * shape[2], shape[3]])


class PatchEncoder(tf.keras.layers.Layer):
    def __init__(self, num_patches, projection_dim):
        super().__init__()
        self.projection = tf.keras.layers.Dense(projection_dim)
        self.position = tf.keras.layers.Embedding(num_patches, projection_dim)
    def call(self, patches):
        positions = tf.range(start=0, limit=tf.shape(patches)[1], delta=1)
        return self.projection(patches) + self.position(positions)


def transformer_block(x, dim, heads, ff_dim, dropout=.1):
    skip = x
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    x = tf.keras.layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)(x, x)
    x = tf.keras.layers.Add()([skip, x])
    skip = x
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)
    x = tf.keras.layers.Dense(ff_dim, activation="gelu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Dense(dim)(x)
    return tf.keras.layers.Add()([skip, x])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--patch-size", type=int, default=7)
    p.add_argument("--projection-dim", type=int, default=64)
    args = p.parse_args()
    set_seeds()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = (x_train[..., None].astype("float32") / 255.0)
    x_test = (x_test[..., None].astype("float32") / 255.0)
    image_size = 28
    if image_size % args.patch_size:
        raise SystemExit("patch-size must divide 28 (e.g., 4 or 7)")
    n_patches = (image_size // args.patch_size) ** 2
    inputs = tf.keras.Input((28, 28, 1))
    x = Patches(args.patch_size)(inputs)
    x = PatchEncoder(n_patches, args.projection_dim)(x)
    for _ in range(4): x = transformer_block(x, args.projection_dim, heads=4, ff_dim=128)
    x = tf.keras.layers.LayerNormalization()(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(.3)(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_split=.1, epochs=args.epochs, batch_size=128)
    print("Test:", model.evaluate(x_test, y_test, return_dict=True))
    model.save("outputs/vision_transformer_fashion_mnist.keras")


if __name__ == "__main__":
    main()
