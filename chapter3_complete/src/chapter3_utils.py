"""Shared utilities for Hands-On Machine Learning, Chapter 3 exercises.

Default data source is sklearn's bundled 8x8 digits dataset so lessons run offline.
Pass --mnist in supported scripts to fetch the book's 28x28 MNIST dataset from OpenML.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_digits, fetch_openml
from sklearn.model_selection import train_test_split


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_data(use_mnist: bool = False, max_samples: int | None = None):
    """Return X_train, X_test, y_train, y_test, image_shape, dataset_name.

    MNIST follows the book's prescribed split: first 60,000 train, last 10,000 test.
    The bundled digits dataset uses a stratified 75/25 split.
    """
    if use_mnist:
        mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = np.asarray(mnist.data, dtype=np.float32)
        y = np.asarray(mnist.target).astype(str)
        X_train, X_test = X[:60000], X[60000:]
        y_train, y_test = y[:60000], y[60000:]
        name = "MNIST (OpenML, 28x28)"
        image_shape = (28, 28)
    else:
        digits = load_digits()
        X = digits.data.astype(np.float32)
        y = digits.target.astype(str)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        name = "sklearn digits (8x8 offline preview)"
        image_shape = (8, 8)
    if max_samples is not None:
        X_train, y_train = X_train[:max_samples], y_train[:max_samples]
    return X_train, X_test, y_train, y_test, image_shape, name


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, Path): return str(obj)
        raise TypeError(f"Cannot serialize {type(obj)}")
    path.write_text(json.dumps(data, indent=2, default=convert), encoding="utf-8")


def plot_digit(image: np.ndarray, image_shape: tuple[int, int], ax=None, title: str | None = None):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(np.asarray(image).reshape(image_shape), cmap="binary")
    ax.axis("off")
    if title:
        ax.set_title(title)
    return ax


def output_dir(script_file: str) -> Path:
    path = Path(script_file).resolve().parent / "outputs"
    path.mkdir(parents=True, exist_ok=True)
    return path
