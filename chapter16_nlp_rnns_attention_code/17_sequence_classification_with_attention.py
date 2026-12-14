"""Toy sequence classifier with self-attention pooling (an attention-based text model)."""
import argparse
import tensorflow as tf
from common import set_seeds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--max-length", type=int, default=120)
    args = p.parse_args()
    set_seeds()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.imdb.load_data(num_words=args.vocab_size)
    x_train = tf.keras.preprocessing.sequence.pad_sequences(x_train, maxlen=args.max_length, padding="post", truncating="post")
    x_test = tf.keras.preprocessing.sequence.pad_sequences(x_test, maxlen=args.max_length, padding="post", truncating="post")
    inputs = tf.keras.Input((args.max_length,), dtype=tf.int32)
    mask = tf.not_equal(inputs, 0)
    x = tf.keras.layers.Embedding(args.vocab_size, 128, mask_zero=True)(inputs)
    attn = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=32)(x, x, attention_mask=mask[:, tf.newaxis, :])
    x = tf.keras.layers.LayerNormalization()(x + attn)
    # Mask-aware mean pooling: padding positions contribute zero.
    weights = tf.cast(mask, x.dtype)[..., tf.newaxis]
    pooled = tf.reduce_sum(x * weights, axis=1) / tf.maximum(tf.reduce_sum(weights, axis=1), 1.0)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, validation_split=.1, epochs=args.epochs, batch_size=128)
    print("Test:", model.evaluate(x_test, y_test, return_dict=True))
    model.save("outputs/imdb_self_attention_classifier.keras")


if __name__ == "__main__":
    main()
