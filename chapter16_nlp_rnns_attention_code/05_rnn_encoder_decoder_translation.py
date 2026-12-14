"""English-to-Spanish encoder-decoder RNN with teacher forcing."""
import argparse
import numpy as np
import tensorflow as tf
from common import make_spa_eng_pairs, set_seeds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--limit-pairs", type=int, default=30000)
    p.add_argument("--max-length", type=int, default=20)
    p.add_argument("--vocab-size", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--units", type=int, default=128)
    args = p.parse_args()
    set_seeds()
    pairs = make_spa_eng_pairs(limit=args.limit_pairs)
    en_texts = np.array([x for x, _ in pairs], dtype=object)
    es_texts = np.array([y for _, y in pairs], dtype=object)
    enc_vec = tf.keras.layers.TextVectorization(max_tokens=args.vocab_size, output_sequence_length=args.max_length)
    dec_vec = tf.keras.layers.TextVectorization(max_tokens=args.vocab_size, output_sequence_length=args.max_length + 1)
    enc_vec.adapt(en_texts)
    dec_vec.adapt([f"startofseq {s} endofseq" for s in es_texts])
    dec_vocab_size = dec_vec.vocabulary_size()
    sos_id = dec_vec.get_vocabulary().index("startofseq")
    eos_id = dec_vec.get_vocabulary().index("endofseq")

    def to_example(en, es):
        encoder_ids = enc_vec(tf.reshape(en, (1,)))[0]
        all_target_ids = dec_vec(tf.reshape(tf.strings.join(["startofseq ", es, " endofseq"]), (1,)))[0]
        return (encoder_ids, all_target_ids[:-1]), all_target_ids[1:]

    ds = tf.data.Dataset.from_tensor_slices((en_texts, es_texts)).shuffle(30000, seed=42)
    ds = ds.map(to_example, num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    split = int(len(pairs) * 0.9)
    # Rebuild deterministic train/validation slices; shuffle only training.
    def make_ds(start, end, shuffle):
        sub = tf.data.Dataset.from_tensor_slices((en_texts[start:end], es_texts[start:end]))
        if shuffle: sub = sub.shuffle(max(1, end-start), seed=42)
        return sub.map(to_example, num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    train_ds = make_ds(0, split, True)
    valid_ds = make_ds(split, len(pairs), False)

    enc_input = tf.keras.Input(shape=(args.max_length,), dtype=tf.int64, name="encoder_ids")
    dec_input = tf.keras.Input(shape=(args.max_length,), dtype=tf.int64, name="decoder_ids")
    enc_emb = tf.keras.layers.Embedding(enc_vec.vocabulary_size(), 128, mask_zero=True)(enc_input)
    _, enc_state = tf.keras.layers.GRU(args.units, return_state=True)(enc_emb)
    dec_emb = tf.keras.layers.Embedding(dec_vocab_size, 128, mask_zero=True)(dec_input)
    dec_seq = tf.keras.layers.GRU(args.units, return_sequences=True)(dec_emb, initial_state=enc_state)
    logits = tf.keras.layers.Dense(dec_vocab_size)(dec_seq)
    model = tf.keras.Model([enc_input, dec_input], logits)
    model.compile(optimizer="nadam", loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="token_accuracy")])
    model.summary()
    model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs)
    model.save("outputs/rnn_encoder_decoder_translation.keras")
    print(f"Saved model. target vocab={dec_vocab_size}; SOS={sos_id}, EOS={eos_id}")


if __name__ == "__main__":
    main()
