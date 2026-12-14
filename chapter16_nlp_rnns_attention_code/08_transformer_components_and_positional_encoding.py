"""Keras building blocks: sinusoidal positional encodings and multi-head attention."""
import numpy as np
import tensorflow as tf
from common import set_seeds


class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, max_length, embed_size, **kwargs):
        super().__init__(**kwargs)
        if embed_size % 2:
            raise ValueError("embed_size must be even")
        pos, dim = np.meshgrid(np.arange(max_length), 2 * np.arange(embed_size // 2))
        enc = np.empty((1, max_length, embed_size), dtype=np.float32)
        denom = np.power(10000.0, dim / embed_size)
        enc[0, :, 0::2] = np.sin(pos / denom).T
        enc[0, :, 1::2] = np.cos(pos / denom).T
        self.positional = tf.constant(enc)
        self.supports_masking = True

    def call(self, inputs):
        return inputs + tf.cast(self.positional[:, :tf.shape(inputs)[1]], inputs.dtype)


def main():
    set_seeds()
    batch, length, dim = 2, 6, 32
    x = tf.random.normal((batch, length, dim))
    encoded = PositionalEncoding(128, dim)(x)
    attn = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=dim // 4)
    mask = tf.ones((batch, length, length), dtype=tf.bool)
    y = attn(encoded, encoded, attention_mask=mask)
    print("Input:", x.shape, "positional:", encoded.shape, "attention:", y.shape)


if __name__ == "__main__":
    main()
