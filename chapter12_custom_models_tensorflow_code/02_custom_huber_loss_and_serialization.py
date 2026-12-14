"""Chapter 12 - Function-based and class-based custom Huber losses."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="Chapter12")
class HuberLoss(tf.keras.losses.Loss):
    def __init__(self, threshold: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        self.threshold = float(threshold)

    def call(self, y_true, y_pred):
        error = y_true - y_pred
        abs_error = tf.abs(error)
        small = abs_error < self.threshold
        squared = 0.5 * tf.square(error)
        linear = self.threshold * abs_error - 0.5 * self.threshold**2
        return tf.where(small, squared, linear)

    def get_config(self):
        return {**super().get_config(), "threshold": self.threshold}


def huber_fn(y_true, y_pred):
    """Function version: returns one loss value per sample/element."""
    error = y_true - y_pred
    small = tf.abs(error) < 1.0
    return tf.where(small, 0.5 * tf.square(error), tf.abs(error) - 0.5)


def create_huber(threshold: float = 1.0):
    """Closure version; remember to recreate it with the same threshold on load."""
    if threshold <= 0:
        raise ValueError("threshold must be > 0")

    def configured_huber(y_true, y_pred):
        error = y_true - y_pred
        abs_error = tf.abs(error)
        return tf.where(
            abs_error < threshold,
            0.5 * tf.square(error),
            threshold * abs_error - 0.5 * threshold**2,
        )

    return configured_huber


def build_regressor():
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(4,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])


def main() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(800, 4)).astype("float32")
    y = (2 * X[:, :1] - 0.7 * X[:, 1:2] + 0.3 * X[:, 2:3] + rng.normal(0, 0.3, (800, 1))).astype("float32")

    model = build_regressor()
    model.compile(optimizer="nadam", loss=HuberLoss(threshold=1.5), metrics=["mae"])
    model.fit(X, y, validation_split=0.2, epochs=5, batch_size=32, verbose=2)

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / "custom_huber_model.keras"
    model.save(model_path)
    restored = tf.keras.models.load_model(model_path, custom_objects={"HuberLoss": HuberLoss})
    print("Saved and restored model:", model_path)
    print("Restored model evaluation:", restored.evaluate(X, y, verbose=0))

    # Demonstrate the function-based version too.
    function_model = build_regressor()
    function_model.compile(optimizer="nadam", loss=create_huber(1.5))
    function_model.fit(X, y, epochs=1, batch_size=32, verbose=0)
    print("Function-based custom loss training completed.")


if __name__ == "__main__":
    main()
