"""TextVectorization: vocabulary learning, integer IDs, counts, and TF-IDF.

The lab uses short local sample sentences; no data download is required.
Run: python 08_text_vectorization_tfidf.py
"""
from __future__ import annotations

import tensorflow as tf


def main() -> None:
    training_text = tf.constant([
        "To be, or not to be",
        "That is the question",
        "Machine learning learns patterns from data",
        "TensorFlow builds data pipelines",
        "Learning from data is useful",
    ])

    integer_vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=1000,
        output_mode="int",
        output_sequence_length=8,
    )
    integer_vectorizer.adapt(training_text)
    print("Vocabulary:", integer_vectorizer.get_vocabulary())
    print("Integer IDs:\n", integer_vectorizer(training_text[:2]).numpy())

    multi_hot = tf.keras.layers.TextVectorization(output_mode="multi_hot")
    multi_hot.adapt(training_text)
    print("Multi-hot:\n", multi_hot(training_text[:2]).numpy())

    count_vectorizer = tf.keras.layers.TextVectorization(output_mode="count")
    count_vectorizer.adapt(training_text)
    print("Counts:\n", count_vectorizer(training_text[:2]).numpy())

    tfidf = tf.keras.layers.TextVectorization(output_mode="tf_idf")
    tfidf.adapt(training_text)
    print("TF-IDF:\n", tfidf(training_text[:2]).numpy())

    # Custom standardization/splitting and n-grams can be configured when
    # needed. The default layer lowercases and strips punctuation.
    bigrams = tf.keras.layers.TextVectorization(
        ngrams=2, output_mode="multi_hot", standardize="lower_and_strip_punctuation"
    )
    bigrams.adapt(training_text)
    print("Unigrams + bigrams:\n", bigrams(training_text[:2]).numpy())


if __name__ == "__main__":
    main()
