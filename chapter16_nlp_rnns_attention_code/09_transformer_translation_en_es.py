"""Train a compact encoder-decoder Transformer for English-to-Spanish translation."""
import argparse
import numpy as np
import tensorflow as tf
from common import make_spa_eng_pairs, set_seeds


class PositionalEncoding(tf.keras.layers.Layer):
    def __init__(self, max_length, dim):
        super().__init__()
        p, i = np.meshgrid(np.arange(max_length), 2 * np.arange(dim // 2))
        denom = np.power(10000.0, i / dim)
        pe = np.zeros((1, max_length, dim), np.float32)
        pe[0, :, 0::2] = np.sin(p / denom).T
        pe[0, :, 1::2] = np.cos(p / denom).T
        self.pe = tf.constant(pe)
        self.supports_masking = True
    def call(self, x):
        return x + tf.cast(self.pe[:, :tf.shape(x)[1]], x.dtype)


def build_model(enc_vocab_size, dec_vocab_size, max_len, dim=128, heads=4, blocks=2, ff_dim=256, dropout=.1):
    enc_ids = tf.keras.Input((max_len,), dtype=tf.int64, name="encoder_ids")
    dec_ids = tf.keras.Input((max_len,), dtype=tf.int64, name="decoder_ids")
    enc_pad = tf.not_equal(enc_ids, 0)[:, tf.newaxis, :]
    dec_pad = tf.not_equal(dec_ids, 0)[:, tf.newaxis, :]
    causal = tf.linalg.band_part(tf.ones((max_len, max_len), tf.bool), -1, 0)
    enc_emb = tf.keras.layers.Embedding(enc_vocab_size, dim, mask_zero=True)(enc_ids)
    dec_emb = tf.keras.layers.Embedding(dec_vocab_size, dim, mask_zero=True)(dec_ids)
    pe = PositionalEncoding(max_len, dim)
    enc = pe(enc_emb); dec = pe(dec_emb)
    for _ in range(blocks):
        skip = enc
        a = tf.keras.layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)(
            enc, enc, attention_mask=enc_pad)
        enc = tf.keras.layers.LayerNormalization()(skip + tf.keras.layers.Dropout(dropout)(a))
        skip = enc
        f = tf.keras.layers.Dense(ff_dim, activation="relu")(enc)
        f = tf.keras.layers.Dense(dim)(f)
        enc = tf.keras.layers.LayerNormalization()(skip + tf.keras.layers.Dropout(dropout)(f))
    enc_outputs = enc
    for _ in range(blocks):
        skip = dec
        a = tf.keras.layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)(
            dec, dec, attention_mask=causal[tf.newaxis, :, :] & dec_pad)
        dec = tf.keras.layers.LayerNormalization()(skip + tf.keras.layers.Dropout(dropout)(a))
        skip = dec
        cross = tf.keras.layers.MultiHeadAttention(num_heads=heads, key_dim=dim // heads, dropout=dropout)(
            dec, enc_outputs, attention_mask=enc_pad)
        dec = tf.keras.layers.LayerNormalization()(skip + tf.keras.layers.Dropout(dropout)(cross))
        skip = dec
        f = tf.keras.layers.Dense(ff_dim, activation="relu")(dec)
        f = tf.keras.layers.Dense(dim)(f)
        dec = tf.keras.layers.LayerNormalization()(skip + tf.keras.layers.Dropout(dropout)(f))
    logits = tf.keras.layers.Dense(dec_vocab_size)(dec)
    return tf.keras.Model([enc_ids, dec_ids], logits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--limit-pairs", type=int, default=25000)
    p.add_argument("--max-length", type=int, default=30)
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dim", type=int, default=128)
    args = p.parse_args()
    set_seeds()
    pairs = make_spa_eng_pairs(limit=args.limit_pairs)
    en = np.array([a for a, _ in pairs], dtype=object)
    es = np.array([f"startofseq {b} endofseq" for _, b in pairs], dtype=object)
    enc_vec = tf.keras.layers.TextVectorization(max_tokens=args.vocab_size, output_sequence_length=args.max_length)
    dec_vec = tf.keras.layers.TextVectorization(max_tokens=args.vocab_size, output_sequence_length=args.max_length + 1)
    enc_vec.adapt(en); dec_vec.adapt(es)
    vocab = dec_vec.get_vocabulary(); vocab_size = len(vocab)
    enc_vocab_size = len(enc_vec.get_vocabulary())
    def make_example(a, b):
        x = enc_vec(tf.reshape(a, (1,)))[0]
        ids = dec_vec(tf.reshape(b, (1,)))[0]
        return (x, ids[:-1]), ids[1:]
    split = int(len(pairs) * .9)
    def dataset(start, end, shuffle):
        ds = tf.data.Dataset.from_tensor_slices((en[start:end], es[start:end]))
        if shuffle: ds = ds.shuffle(max(1, end-start), seed=42)
        return ds.map(make_example, num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    model = build_model(enc_vocab_size, vocab_size, args.max_length, dim=args.dim)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="token_accuracy")])
    model.summary()
    model.fit(dataset(0, split, True), validation_data=dataset(split, len(pairs), False), epochs=args.epochs)
    model.save("outputs/transformer_en_es.keras")
    enc_vec_layer = tf.keras.layers.StringLookup(vocabulary=enc_vec.get_vocabulary()[2:], mask_token="", oov_token="[UNK]")
    # Save vocabularies for reproducible inference experiments.
    import json
    with open("outputs/encoder_vocab.json", "w", encoding="utf-8") as f: json.dump(enc_vec.get_vocabulary(), f)
    with open("outputs/decoder_vocab.json", "w", encoding="utf-8") as f: json.dump(vocab, f)
    print("Saved model and vocabularies under outputs/.")


if __name__ == "__main__":
    main()
