#!/usr/bin/env python3
"""Lesson 9.17 - Other algorithms for anomaly and novelty detection.

Compares EllipticEnvelope (Fast-MCD), IsolationForest, LOF, One-Class SVM,
and PCA reconstruction error on synthetic data. The comparison is educational;
it does not imply these methods are interchangeable or production-ready.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.datasets import make_blobs
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def make_detection_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two normal modes plus scattered anomalies; keep train set clean."""
    rng = np.random.default_rng(RANDOM_STATE)
    centers = np.array([[-2.0, 0.0], [2.0, 0.6]])
    covs = [np.array([[0.65, 0.25], [0.25, 0.45]]),
            np.array([[0.55, -0.20], [-0.20, 0.50]])]
    train_parts = [rng.multivariate_normal(centers[0], covs[0], 700),
                   rng.multivariate_normal(centers[1], covs[1], 700)]
    test_normal_parts = [rng.multivariate_normal(centers[0], covs[0], 250),
                         rng.multivariate_normal(centers[1], covs[1], 250)]
    X_train = np.vstack(train_parts)
    X_normal = np.vstack(test_normal_parts)
    # Uniformly scattered points mostly outside the two normal regions.
    # Broad uniform samples create unusual points, including a few near normal regions.
    # Keeping some overlap makes the benchmark less artificially easy.
    X_anomaly = rng.uniform(low=[-6.0, -4.5], high=[6.0, 5.0], size=(120, 2))
    X_test = np.vstack([X_normal, X_anomaly])
    y_test = np.r_[np.zeros(len(X_normal), dtype=int), np.ones(len(X_anomaly), dtype=int)]
    return X_train, X_test, y_test, X_anomaly


def evaluate_detector(name: str, model, X_train: np.ndarray, X_test: np.ndarray,
                      y_test: np.ndarray, *, lof: bool = False) -> tuple[np.ndarray, dict]:
    model.fit(X_train)
    # LOF novelty mode supports predicting new observations after fitting on clean data.
    raw = model.predict(X_test)
    pred = (raw == -1).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    metrics = {
        "name": name,
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "flagged": int(pred.sum()),
    }
    return pred, metrics


def run_pca_experiment(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Fit PCA on clean high-dimensional data; anomalous samples have extra noise."""
    n_features = 12
    latent_dim = 3
    W = rng.normal(size=(latent_dim, n_features))
    Z_train = rng.normal(size=(900, latent_dim))
    Z_test = rng.normal(size=(300, latent_dim))
    X_train = Z_train @ W + 0.12 * rng.normal(size=(len(Z_train), n_features))
    X_normal = Z_test @ W + 0.12 * rng.normal(size=(len(Z_test), n_features))
    X_anomaly = rng.normal(scale=2.8, size=(70, n_features))
    X_test = np.vstack([X_normal, X_anomaly])
    y_test = np.r_[np.zeros(len(X_normal), dtype=int), np.ones(len(X_anomaly), dtype=int)]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    pca = PCA(n_components=latent_dim, random_state=RANDOM_STATE)
    pca.fit(X_train_s)
    reconstructed = pca.inverse_transform(pca.transform(X_test_s))
    errors = np.mean((X_test_s - reconstructed) ** 2, axis=1)
    # Calibrate on the training set's reconstruction errors, not on test labels.
    train_reconstructed = pca.inverse_transform(pca.transform(X_train_s))
    train_errors = np.mean((X_train_s - train_reconstructed) ** 2, axis=1)
    threshold = float(np.percentile(train_errors, 97.5))
    pred = (errors > threshold).astype(int)
    return errors, y_test, pred, threshold, pca.explained_variance_ratio_


def main() -> int:
    rng = np.random.default_rng(RANDOM_STATE)
    X_train, X_test, y_test, _ = make_detection_dataset()

    # These models are trained only on clean training observations.
    models = [
        ("EllipticEnvelope (Fast-MCD)", EllipticEnvelope(contamination=0.08, random_state=RANDOM_STATE)),
        ("Isolation Forest", IsolationForest(n_estimators=250, contamination=0.08,
                                               random_state=RANDOM_STATE, n_jobs=-1)),
        ("LOF (novelty=True)", LocalOutlierFactor(n_neighbors=25, novelty=True,
                                                    contamination=0.08)),
        ("One-Class SVM", OneClassSVM(kernel="rbf", gamma="scale", nu=0.08)),
    ]

    results = []
    predictions = {}
    for name, model in models:
        pred, metrics = evaluate_detector(name, model, X_train, X_test, y_test)
        results.append(metrics)
        predictions[name] = pred

    errors, pca_y, pca_pred, pca_threshold, explained = run_pca_experiment(rng)
    pca_tn, pca_fp, pca_fn, pca_tp = confusion_matrix(pca_y, pca_pred, labels=[0, 1]).ravel()
    pca_metrics = {
        "name": "PCA reconstruction error",
        "precision": precision_score(pca_y, pca_pred, zero_division=0),
        "recall": recall_score(pca_y, pca_pred, zero_division=0),
        "tn": int(pca_tn), "fp": int(pca_fp), "fn": int(pca_fn), "tp": int(pca_tp),
        "flagged": int(pca_pred.sum()),
    }
    results.append(pca_metrics)

    print("=== 2D anomaly detection comparison ===")
    print(f"Clean train: {len(X_train)} | Test: {len(X_test)} | Actual anomalies: {int(y_test.sum())}")
    print("All models trained on the clean training set; contamination/nu are illustrative settings.\n")
    print(f"{'Model':31s} {'Precision':>10s} {'Recall':>9s} {'TN':>5s} {'FP':>5s} {'FN':>5s} {'TP':>5s}")
    for m in results[:-1]:
        print(f"{m['name']:31s} {m['precision']:10.3f} {m['recall']:9.3f} {m['tn']:5d} {m['fp']:5d} {m['fn']:5d} {m['tp']:5d}")

    print("\n=== PCA reconstruction-error experiment (separate 12D dataset) ===")
    print(f"PCA components: 3 / 12")
    print(f"Explained variance ratios: {np.round(explained, 3)}")
    print(f"Training-calibrated 97.5th percentile threshold: {pca_threshold:.4f}")
    print(f"Precision: {pca_metrics['precision']:.3f} | Recall: {pca_metrics['recall']:.3f}")
    print(f"TN={pca_tn}, FP={pca_fp}, FN={pca_fn}, TP={pca_tp}")

    # Score/decision boundary visualizations.
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    ax = axes[0, 0]
    ax.scatter(X_train[:, 0], X_train[:, 1], s=9, alpha=0.35, label="clean train")
    ax.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1], s=10, alpha=0.45, label="test normal")
    ax.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], s=24, marker="x", label="test anomaly")
    ax.set_title("Synthetic dataset")
    ax.legend(fontsize=8)

    plot_names = ["Isolation Forest", "LOF (novelty=True)", "One-Class SVM", "EllipticEnvelope (Fast-MCD)"]
    for ax, name in zip([axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]], plot_names):
        pred = predictions[name]
        ax.scatter(X_test[pred == 0, 0], X_test[pred == 0, 1], s=12, alpha=0.45, label="predicted normal")
        ax.scatter(X_test[pred == 1, 0], X_test[pred == 1, 1], s=26, marker="x", label="flagged")
        ax.set_title(name)
        ax.legend(fontsize=8)

    ax = axes[1, 2]
    n_normal = int((pca_y == 0).sum())
    ax.hist(errors[:n_normal], bins=30, alpha=0.7, label="normal")
    ax.hist(errors[n_normal:], bins=25, alpha=0.7, label="anomaly")
    ax.axvline(pca_threshold, linestyle="--", label="97.5% train threshold")
    ax.set_title("PCA reconstruction error (12D)")
    ax.set_xlabel("Mean squared reconstruction error")
    ax.legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle("Lesson 9.17 — Other anomaly / novelty detection methods", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path = "/mnt/data/lesson_9_17_anomaly_algorithms.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    print(f"\nSaved plot: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # give a useful error instead of a cryptic traceback
        print(f"Error: {exc}", file=sys.stderr)
        raise
