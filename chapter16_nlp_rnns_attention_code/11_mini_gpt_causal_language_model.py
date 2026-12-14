"""A small GPT-style decoder-only Transformer language model for next-character prediction."""
import argparse
import numpy as np
import tensorflow as tf
from common import shakespeare_text, set_seeds


class DecoderBlock(tf.keras.layers.Layer):
    def __init__(self, dim, heads, ff_dim, dropout=.1):
        super().__init__()
        self.attn = tf.keras.layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)
        self.norm1 = tf.keras.layers.LayerNormalization()
        self.ffn = tf.keras.Sequential([tf.keras.layers.Dense(ff_dim, activation="gelu"), tf.keras.layers.Dense(dim)])
        self.norm2 = tf.keras.layers.LayerNormalization()
        self.drop = tf.keras.layers.Dropout(dropout)
    def call(self, x, training=False):
        a = self.attn(x, x, use_causal_mask=True, training=training)
        x = self.norm1(x + self.drop(a, training=training))
        f = self.ffn(x, training=training)
        return self.norm2(x + self.drop(f, training=training))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seq-length", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit-chars", type=int, default=200000)
    p.add_argument("--dim", type=int, default=128)
    args = p.parse_args()
    set_seeds()
    text = shakespeare_text()
    vec = tf.keras.layers.TextVectorization(split="character", standardize="lower")
    vec.adapt([text])
    ids = tf.cast(vec([text])[0] - 2, tf.int32)
    ids = ids[:args.limit_chars] if args.limit_chars else ids
    vocab_size = vec.vocabulary_size() - 2
    ds = tf.data.Dataset.from_tensor_slices(ids).window(args.seq_length + 1, shift=1, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(args.seq_length + 1)).shuffle(50000, seed=42).batch(args.batch_size)
    ds = ds.map(lambda w: (w[:, :-1], w[:, 1:])).prefetch(tf.data.AUTOTUNE)
    tokens = tf.keras.Input((None,), dtype=tf.int32)
    positions = tf.range(tf.shape(tokens)[1])[tf.newaxis, :]
    x = tf.keras.layers.Embedding(vocab_size, args.dim)(tokens)
    pos_emb = tf.keras.layers.Embedding(args.seq_length, args.dim)(positions)
    x = x + pos_emb
    for _ in range(3):
        x = DecoderBlock(args.dim, heads=4, ff_dim=4*args.dim)(x)
    logits = tf.keras.layers.Dense(vocab_size)(x)
    model = tf.keras.Model(tokens, logits)
    model.compile(optimizer=tf.keras.optimizers.Adam(3e-4),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy()])
    model.fit(ds, epochs=args.epochs)
    model.save("outputs/mini_gpt_char.keras")
    print("Saved outputs/mini_gpt_char.keras")


if __name__ == "__main__":
    main()
