"""Shared utilities for Chapter 19's independent labs."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
OUTPUTS = ROOT / "outputs"


def require_tensorflow():
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is not installed. Activate your environment and run: "
            "python -m pip install -r requirements.txt"
        ) from exc


def seed_everything(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf = require_tensorflow()
    tf.keras.utils.set_random_seed(seed)


def load_mnist(sample_size: int | None = None, seed: int = 42):
    """Return MNIST arrays as float32 [0, 255], shape (N, 28, 28, 1)."""
    tf = require_tensorflow()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    rng = np.random.default_rng(seed)
    if sample_size is not None and sample_size < len(x_train):
        idx = rng.permutation(len(x_train))[:sample_size]
        x_train, y_train = x_train[idx], y_train[idx]
    x_train = x_train.astype("float32")[..., np.newaxis]
    x_test = x_test.astype("float32")[..., np.newaxis]
    return (x_train, y_train.astype("int64")), (x_test, y_test.astype("int64"))


def build_mnist_model(hidden_units: int = 128, learning_rate: float = 1e-3,
                      optimizer_name: str = "adam"):
    tf = require_tensorflow()
    inputs = tf.keras.Input(shape=(28, 28, 1), dtype=tf.float32, name="inputs")
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="normalize_0_1")(inputs)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(hidden_units, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="mnist_classifier")
    optimizer = tf.keras.optimizers.get(optimizer_name)
    optimizer.learning_rate = learning_rate
    model.compile(optimizer=optimizer,
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def export_saved_model(model, destination: str | Path) -> Path:
    """Export a TF Serving-compatible SavedModel with serving_default signature."""
    tf = require_tensorflow()
    destination = str(destination)
    tf.io.gfile.makedirs(destination)

    @tf.function(input_signature=[
        tf.TensorSpec(shape=[None, 28, 28, 1], dtype=tf.float32, name="inputs")
    ])
    def serving_default(inputs):
        return {"outputs": model(inputs, training=False)}

    tf.saved_model.save(model, destination,
                        signatures={"serving_default": serving_default})
    return Path(destination)


def load_test_batch(count: int = 3):
    (_, _), (x_test, y_test) = load_mnist(sample_size=1)
    # The helper above returns the full test set; only take a small request batch.
    return x_test[:count], y_test[:count]


def save_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def model_version_path(model_name: str, version: str | int) -> Path:
    return MODELS_DIR / model_name / str(version)


def print_device_summary() -> None:
    tf = require_tensorflow()
    print("TensorFlow:", tf.__version__)
    print("Build info:", tf.sysconfig.get_build_info())
    print("Physical CPUs:", tf.config.list_physical_devices("CPU"))
    print("Physical GPUs:", tf.config.list_physical_devices("GPU"))
