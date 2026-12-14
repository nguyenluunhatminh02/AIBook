"""Encoder-decoder translation with bidirectional LSTM and Luong-style attention."""
import argparse
import numpy as np
import tensorflow as tf
from common import make_spa_eng_pairs, set_seeds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--limit-pairs", type=int, default=20000)
    p.add_argument("--max-length", type=int, default=24)
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    set_seeds()
    pairs = make_spa_eng_pairs(limit=args.limit_pairs)
    en = np.array([a for a, _ in pairs], dtype=object)
    es = np.array([f"startofseq {b} endofseq" for _, b in pairs], dtype=object)
    enc_vec = tf.keras.layers.TextVectorization(max_tokens=args.vocab_size, output_sequence_length=args.max_length)
    dec_vec = tf.keras.layers.TextVectorization(max_tokens=args.vocab_size, output_sequence_length=args.max_length + 1)
    enc_vec.adapt(en); dec_vec.adapt(es)

    def prepare(a, b):
        x = enc_vec(tf.reshape(a, (1,)))[0]
        y_full = dec_vec(tf.reshape(b, (1,)))[0]
        return (x, y_full[:-1]), y_full[1:]

    split = int(len(pairs) * .9)
    def ds_for(start, end, shuffle):
        ds = tf.data.Dataset.from_tensor_slices((en[start:end], es[start:end]))
        if shuffle: ds = ds.shuffle(max(1, end-start), seed=42)
        return ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    enc_ids = tf.keras.Input((args.max_length,), dtype=tf.int64, name="source_ids")
    dec_ids = tf.keras.Input((args.max_length,), dtype=tf.int64, name="target_ids")
    enc_emb = tf.keras.layers.Embedding(enc_vec.vocabulary_size(), 128, mask_zero=True)(enc_ids)
    enc_seq, fh, fc, bh, bc = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True, return_state=True), merge_mode="concat"
    )(enc_emb)
    # Concatenate directional states so the decoder receives a compact context.
    h = tf.keras.layers.Concatenate()([fh, bh])
    c = tf.keras.layers.Concatenate()([fc, bc])
    dec_emb = tf.keras.layers.Embedding(dec_vec.vocabulary_size(), 128, mask_zero=True)(dec_ids)
    dec_seq = tf.keras.layers.LSTM(256, return_sequences=True)(dec_emb, initial_state=[h, c])
    attended = tf.keras.layers.Attention()([dec_seq, enc_seq])
    merged = tf.keras.layers.Concatenate()([dec_seq, attended])
    output = tf.keras.layers.Dense(dec_vec.vocabulary_size())(merged)
    model = tf.keras.Model([enc_ids, dec_ids], output)
    model.compile(optimizer="nadam", loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["sparse_categorical_accuracy"])
    model.fit(ds_for(0, split, True), validation_data=ds_for(split, len(pairs), False), epochs=args.epochs)
    model.save("outputs/rnn_attention_translation.keras")
    print("Saved outputs/rnn_attention_translation.keras")


if __name__ == "__main__":
    main()
