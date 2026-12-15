"""Utilities for Chapter 4 text-classification labs.

The included CSV is a tiny synthetic offline demo corpus, not Rotten Tomatoes.
For book-aligned experiments use load_rotten_tomatoes() and pretrained models.
"""
from __future__ import annotations
import re
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OFFLINE_DATA = ROOT / "data" / "offline_movie_reviews.csv"


def load_offline_demo() -> pd.DataFrame:
    if not OFFLINE_DATA.exists():
        raise FileNotFoundError(f"Offline demo data not found: {OFFLINE_DATA}")
    df = pd.read_csv(OFFLINE_DATA)
    required = {"text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("This chapter demo expects binary labels 0/1.")
    return df


def load_rotten_tomatoes(max_train: int | None = None, max_test: int | None = None):
    """Load the official rotten_tomatoes split via Hugging Face datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install optional dependencies: pip install -r requirements-llm.txt") from exc
    dataset = load_dataset("rotten_tomatoes")
    train = dataset["train"].to_pandas()[["text", "label"]]
    test = dataset["test"].to_pandas()[["text", "label"]]
    if max_train:
        train = train.sample(n=min(max_train, len(train)), random_state=42).reset_index(drop=True)
    if max_test:
        test = test.sample(n=min(max_test, len(test)), random_state=42).reset_index(drop=True)
    return train, test


def split_demo(df: pd.DataFrame, test_size: float = 0.25, random_state: int = 42):
    from sklearn.model_selection import train_test_split
    train, test = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df["label"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def evaluate(y_true: Iterable[int], y_pred: Iterable[int], method: str = "method") -> dict:
    y_true = np.asarray(list(y_true), dtype=int)
    y_pred = np.asarray(list(y_pred), dtype=int)
    labels = [0, 1]
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "method": method,
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "negative_precision": float(report["0"]["precision"]),
        "negative_recall": float(report["0"]["recall"]),
        "negative_f1": float(report["0"]["f1-score"]),
        "positive_precision": float(report["1"]["precision"]),
        "positive_recall": float(report["1"]["recall"]),
        "positive_f1": float(report["1"]["f1-score"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def print_report(y_true, y_pred):
    print(classification_report(y_true, y_pred, labels=[0, 1], target_names=["Negative Review", "Positive Review"], zero_division=0))


def save_metrics(metrics: list[dict], filename: str = "metrics.csv") -> Path:
    out = ROOT / "outputs" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).drop(columns=["confusion_matrix"], errors="ignore").to_csv(out, index=False)
    return out


def parse_sentiment_label(text: str) -> int | None:
    """Return 1 for positive, 0 for negative, None if output is ambiguous."""
    s = re.sub(r"[^a-z]+", " ", str(text).lower()).strip()
    words = set(s.split())
    if "positive" in words or "pos" in words:
        return 1
    if "negative" in words or "neg" in words:
        return 0
    return None


def get_device() -> int:
    try:
        import torch
        return 0 if torch.cuda.is_available() else -1
    except Exception:
        return -1
