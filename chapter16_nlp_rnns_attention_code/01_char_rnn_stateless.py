"""Train a stateless character GRU language model and sample generated text."""
import argparse
import numpy as np
import tensorflow as tf
from common import shakespeare_text, set_seeds, make_output_dir
from pathlib import Path


def build_windows(ids, seq_length, batch_size):
    ds = tf.data.Dataset.from_tensor_slices(ids)
    ds = ds.window(seq_length + 1, shift=1, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(seq_length + 1))
    ds = ds.shuffle(100_000, seed=42).batch(batch_size)
    return ds.map(lambda w: (w[:, :-1], w[:, 1:])).prefetch(tf.data.AUTOTUNE)


def sample_next(logits, temperature=1.0, top_k=0):
    logits = tf.cast(logits, tf.float32)
    temperature = max(float(temperature), 1e-5)
    logits = logits / temperature
    if top_k > 0:
        values, _ = tf.math.top_k(logits, k=min(top_k, int(logits.shape[-1])))
        cutoff = values[..., -1, tf.newaxis]
        logits = tf.where(logits < cutoff, tf.constant(-1e9, logits.dtype), logits)
    return int(tf.random.categorical(logits[tf.newaxis, :], 1)[0, 0].numpy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--seq-length", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--units", type=int, default=128)
    p.add_argument("--limit-chars", type=int, default=250000)
    p.add_argument("--generate", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=8)
    args = p.parse_args()
    set_seeds()
    text = shakespeare_text()
    vec = tf.keras.layers.TextVectorization(split="character", standardize="lower")
    vec.adapt([text])
    ids = tf.cast(vec([text])[0] - 2, tf.int32)
    if args.limit_chars:
        ids = ids[:args.limit_chars]
    vocab = vec.get_vocabulary()[2:]
    n_tokens = len(vocab)
    ds = build_windows(ids, args.seq_length, args.batch_size)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(None,), dtype=tf.int32),
        tf.keras.layers.Embedding(n_tokens, 64),
        tf.keras.layers.GRU(args.units, return_sequences=True),
        tf.keras.layers.Dense(n_tokens)
    ])
    model.compile(optimizer="nadam", loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    model.summary()
    model.fit(ds, epochs=args.epochs)
    seed_text = "to be or not to be"
    seed_ids = [max(0, vocab.index(ch)) if ch in vocab else 0 for ch in seed_text.lower()]
    generated = list(seed_ids)
    for _ in range(args.generate):
        context = generated[-args.seq_length:]
        x = tf.constant([context], dtype=tf.int32)
        logits = model(x, training=False)[0, -1]
        generated.append(sample_next(logits, args.temperature, args.top_k))
    output = "".join(vocab[i] for i in generated)
    print("\n--- GENERATED TEXT ---\n", output)
    out = make_output_dir() / "char_rnn_generated.txt"
    out.write_text(output, encoding="utf-8")
    model.save("outputs/char_rnn_stateless.keras")
    print(f"Saved: {out} and outputs/char_rnn_stateless.keras")


if __name__ == "__main__":
    main()
