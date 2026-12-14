"""Use a pretrained TensorFlow Hub sentence encoder as a Keras layer.

The module is downloaded from TF Hub on first run and cached in a local
folder. This requires network access. Check the module's current availability
and license before using it in a production application.

Run: python 13_tensorflow_hub_sentence_embeddings.py
"""
from __future__ import annotations

import os
from pathlib import Path
import tensorflow as tf


def main() -> None:
    cache_dir = Path("data/tfhub_cache").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TFHUB_CACHE_DIR"] = str(cache_dir)

    try:
        import tensorflow_hub as hub
    except ImportError as exc:
        raise SystemExit("Install optional dependency: pip install tensorflow-hub") from exc

    module_url = "https://tfhub.dev/google/nnlm-en-dim50/2"
    encoder = hub.KerasLayer(module_url, trainable=False, dtype=tf.string)
    sentences = tf.constant([
        "TensorFlow data pipelines can improve throughput.",
        "Preprocessing should be consistent between training and serving.",
    ])
    embeddings = encoder(sentences)
    print("Embedding shape:", embeddings.shape)
    print("First embedding preview:", embeddings[0, :10].numpy())

    # Example classifier head. Fine-tuning is module-dependent; keep the
    # encoder frozen unless its documentation explicitly supports training.
    inputs = tf.keras.Input(shape=(), dtype=tf.string)
    x = encoder(inputs)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    print(model.summary())


if __name__ == "__main__":
    main()
