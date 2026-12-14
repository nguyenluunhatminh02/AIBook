"""Chapter 12 - Custom streaming metrics (Huber mean and precision)."""
from __future__ import annotations

import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="Chapter12")
class HuberMetric(tf.keras.metrics.Metric):
    def __init__(self, threshold=1.0, name="huber_metric", **kwargs):
        super().__init__(name=name, **kwargs)
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        self.threshold = float(threshold)
        self.total = self.add_weight(name="total", initializer="zeros")
        self.count = self.add_weight(name="count", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        error = tf.cast(y_true, self.dtype) - tf.cast(y_pred, self.dtype)
        abs_error = tf.abs(error)
        values = tf.where(
            abs_error < self.threshold,
            0.5 * tf.square(error),
            self.threshold * abs_error - 0.5 * self.threshold**2,
        )
        if sample_weight is not None:
            sample_weight = tf.cast(sample_weight, self.dtype)
            values = values * sample_weight
            count = tf.reduce_sum(tf.ones_like(values) * sample_weight)
        else:
            count = tf.cast(tf.size(values), self.dtype)
        self.total.assign_add(tf.reduce_sum(values))
        self.count.assign_add(count)

    def result(self):
        return tf.math.divide_no_nan(self.total, self.count)

    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)

    def get_config(self):
        return {**super().get_config(), "threshold": self.threshold}


@tf.keras.utils.register_keras_serializable(package="Chapter12")
class StreamingPrecision(tf.keras.metrics.Metric):
    def __init__(self, threshold=0.5, name="streaming_precision", **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = float(threshold)
        self.tp = self.add_weight(name="true_positives", initializer="zeros")
        self.fp = self.add_weight(name="false_positives", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.cast(y_true, tf.bool)
        y_pred = tf.cast(y_pred >= self.threshold, tf.bool)
        tp = tf.cast(tf.logical_and(y_true, y_pred), self.dtype)
        fp = tf.cast(tf.logical_and(tf.logical_not(y_true), y_pred), self.dtype)
        if sample_weight is not None:
            sw = tf.cast(sample_weight, self.dtype)
            tp *= sw
            fp *= sw
        self.tp.assign_add(tf.reduce_sum(tp))
        self.fp.assign_add(tf.reduce_sum(fp))

    def result(self):
        return tf.math.divide_no_nan(self.tp, self.tp + self.fp)

    def reset_state(self):
        self.tp.assign(0.0)
        self.fp.assign(0.0)

    def get_config(self):
        return {**super().get_config(), "threshold": self.threshold}


def main() -> None:
    metric = StreamingPrecision()
    metric.update_state([0, 1, 1, 1, 0, 1, 0, 1], [1, 1, 0, 1, 0, 1, 0, 1])
    print("Precision after first batch:", float(metric.result().numpy()))
    metric.update_state([0, 1, 0, 0, 1, 0, 1, 1], [1, 0, 1, 1, 0, 0, 0, 0])
    print("Overall streaming precision:", float(metric.result().numpy()))
    metric.reset_state()
    print("After reset:", float(metric.result().numpy()))

    rng = np.random.default_rng(4)
    X = rng.normal(size=(700, 4)).astype("float32")
    logits = X[:, :1] - 0.5 * X[:, 1:2]
    y = (logits > 0).astype("float32")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(4,)),
        tf.keras.layers.Dense(12, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[StreamingPrecision(), tf.keras.metrics.Recall()],
    )
    model.fit(X, y, epochs=3, batch_size=32, validation_split=0.2, verbose=2)


if __name__ == "__main__":
    main()
