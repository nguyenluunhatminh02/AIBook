"""Shared helpers for Chapter 16 labs."""
from __future__ import annotations
import os
import random
from pathlib import Path


def set_seeds(seed: int = 42) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def require_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is required for this lab. Install dependencies with: "
            "pip install -r requirements.txt"
        ) from exc
    return tf


def shakespeare_text(cache_dir: str = "data") -> str:
    """Download the public-domain Shakespeare corpus used in the book example."""
    tf = require_tensorflow()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = tf.keras.utils.get_file(
        fname="shakespeare.txt", origin="https://homl.info/shakespeare",
        cache_dir=str(cache.resolve()), cache_subdir="datasets"
    )
    return Path(path).read_text(encoding="utf-8", errors="replace")


def download_spa_eng(cache_dir: str = "data") -> Path:
    """Download/extract the English-Spanish sentence pairs used in the chapter."""
    tf = require_tensorflow()
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = tf.keras.utils.get_file(
        fname="spa-eng.zip",
        origin="https://storage.googleapis.com/download.tensorflow.org/data/spa-eng.zip",
        cache_dir=str(cache.resolve()), cache_subdir="datasets", extract=True
    )
    candidate = Path(zip_path).with_name("spa-eng") / "spa.txt"
    if not candidate.exists():
        # Keras may return the extracted folder path on some versions.
        candidate = Path(zip_path).parent / "spa-eng" / "spa.txt"
    if not candidate.exists():
        raise FileNotFoundError(f"Could not find extracted spa.txt near {zip_path}")
    return candidate


def make_spa_eng_pairs(cache_dir: str = "data", limit: int | None = None, seed: int = 42):
    import numpy as np
    path = download_spa_eng(cache_dir)
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = raw.replace("¡", "").replace("¿", "")
    pairs = []
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
            pairs.append((parts[0].strip().lower(), parts[1].strip().lower()))
    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    if limit:
        pairs = pairs[:limit]
    return pairs


def make_output_dir() -> Path:
    path = Path("outputs")
    path.mkdir(parents=True, exist_ok=True)
    return path
