"""Shared utilities for Hands-On ML, 3rd ed., Chapter 17 practice code.

TensorFlow is imported lazily so NumPy-only checks work without installing it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)


def get_tf():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for the neural-network lessons. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc
    return tf


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    try:
        tf = get_tf()
        tf.keras.utils.set_random_seed(seed)
    except RuntimeError:
        pass


def load_fashion_mnist(
    train_limit: Optional[int] = None,
    test_limit: Optional[int] = None,
    add_channel: bool = False,
    scale: str = "unit",
):
    """Load Fashion MNIST from Keras; first call downloads it if not cached.

    scale='unit' returns float32 in [0, 1]; scale='tanh' returns [-1, 1].
    """
    tf = get_tf()
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    if train_limit is not None:
        x_train, y_train = x_train[:train_limit], y_train[:train_limit]
    if test_limit is not None:
        x_test, y_test = x_test[:test_limit], y_test[:test_limit]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    if scale == "tanh":
        x_train = x_train * 2.0 - 1.0
        x_test = x_test * 2.0 - 1.0
    elif scale != "unit":
        raise ValueError("scale must be 'unit' or 'tanh'")
    if add_channel:
        x_train = x_train[..., np.newaxis]
        x_test = x_test[..., np.newaxis]
    return (x_train, y_train), (x_test, y_test)


def save_history(history, path: str | Path) -> None:
    import json
    output = {k: [float(v) for v in values] for k, values in history.history.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(output, indent=2), encoding="utf-8")


def plot_image_grid(images, path: str | Path, title: str = "Images", n: int = 10,
                    labels=None, cmap: str = "gray", value_range=None) -> None:
    import matplotlib.pyplot as plt
    arr = np.asarray(images)
    arr = arr[:n]
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    cols = min(5, len(arr))
    rows = int(np.ceil(len(arr) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.2), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < len(arr):
            im = arr[i]
            if value_range == "tanh":
                im = (im + 1) / 2
            ax.imshow(im, cmap=cmap, vmin=0, vmax=1)
            if labels is not None:
                ax.set_title(str(labels[i]))
    fig.suptitle(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_json(data, path: str | Path) -> None:
    import json
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
