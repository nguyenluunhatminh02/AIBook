#!/usr/bin/env python3
"""Generate solution data for Lesson 9.17: Other anomaly / novelty detection algorithms.

Trains EllipticEnvelope (Fast-MCD), IsolationForest, LOF (novelty=True),
One-Class SVM on a clean 2D training set, evaluates them on a test set that
contains labelled anomalies, and runs a separate PCA reconstruction-error
experiment on synthetic 12D data.

Outputs:
- lesson_9_17_solutions.json : all data rendered by the interactive HTML
- outputs/anomaly_comparison.png : 2x3 comparison figure
- outputs/detector_metrics.png   : precision / recall bar chart

No sklearn is ever re-run in the browser: the HTML only renders this JSON.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
CONTAMINATION = 0.08
GRID_RES = 100
PERCENTILE = 97.5


# ── Dataset ────────────────────────────────────────────────────────────────
def make_detection_dataset():
    """Two normal modes plus scattered anomalies; keep the train set clean."""
    rng = np.random.default_rng(RANDOM_STATE)
    centers = np.array([[-2.0, 0.0], [2.0, 0.6]])
    covs = [
        np.array([[0.65, 0.25], [0.25, 0.45]]),
        np.array([[0.55, -0.20], [-0.20, 0.50]]),
    ]
    train_parts = [
        rng.multivariate_normal(centers[0], covs[0], 700),
        rng.multivariate_normal(centers[1], covs[1], 700),
    ]
    test_normal_parts = [
        rng.multivariate_normal(centers[0], covs[0], 250),
        rng.multivariate_normal(centers[1], covs[1], 250),
    ]
    X_train = np.vstack(train_parts)
    X_normal = np.vstack(test_normal_parts)
    # Broad uniform samples create unusual points, including a few near the
    # normal regions: some overlap keeps the benchmark from being too easy.
    X_anomaly = rng.uniform(low=[-6.0, -4.5], high=[6.0, 5.0], size=(120, 2))
    X_test = np.vstack([X_normal, X_anomaly])
    y_test = np.r_[np.zeros(len(X_normal), dtype=int), np.ones(len(X_anomaly), dtype=int)]
    return X_train, X_test, y_test


def score_to_pred(raw):
    """sklearn outlier detectors return -1 for outliers, +1 for inliers."""
    return (np.asarray(raw) == -1).astype(int)


def metrics_block(name, key, params, pred, y_test, score_threshold=None):
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    prec = float(precision_score(y_test, pred, zero_division=0))
    rec = float(recall_score(y_test, pred, zero_division=0))
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    out = {
        "key": key,
        "name": name,
        "params": params,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "flagged": int(pred.sum()),
    }
    if score_threshold is not None:
        out["score_threshold"] = float(score_threshold)
    return out


def histogram(values, labels, n_bins=26):
    """Score histogram split by true label (0 = normal, 1 = anomaly)."""
    values = np.asarray(values, dtype=float)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        hi = lo + 1e-9
    edges = np.linspace(lo, hi, n_bins + 1)
    idx = np.clip(np.digitize(values, edges) - 1, 0, n_bins - 1)
    normal = [int(((labels == 0) & (idx == b)).sum()) for b in range(n_bins)]
    anomaly = [int(((labels == 1) & (idx == b)).sum()) for b in range(n_bins)]
    return {
        "edges": [round(float(e), 5) for e in edges],
        "normal": normal,
        "anomaly": anomaly,
        "min": round(lo, 5),
        "max": round(hi, 5),
    }


# ── PCA reconstruction experiment (separate 12D dataset) ───────────────────
def run_pca_experiment(rng):
    n_features = 12
    latent_dim = 3
    W = rng.normal(size=(latent_dim, n_features))
    Z_train = rng.normal(size=(900, latent_dim))
    Z_test = rng.normal(size=(300, latent_dim))
    Xtr = Z_train @ W + 0.12 * rng.normal(size=(len(Z_train), n_features))
    Xn = Z_test @ W + 0.12 * rng.normal(size=(len(Z_test), n_features))
    Xa = rng.normal(scale=2.8, size=(70, n_features))
    Xte = np.vstack([Xn, Xa])
    yte = np.r_[np.zeros(len(Xn), dtype=int), np.ones(len(Xa), dtype=int)]

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    pca = PCA(n_components=latent_dim, random_state=RANDOM_STATE)
    pca.fit(Xtr_s)
    reconstructed = pca.inverse_transform(pca.transform(Xte_s))
    errors = np.mean((Xte_s - reconstructed) ** 2, axis=1)
    # Calibrate on training reconstruction errors, never on test labels.
    train_rec = pca.inverse_transform(pca.transform(Xtr_s))
    train_errors = np.mean((Xtr_s - train_rec) ** 2, axis=1)
    threshold = float(np.percentile(train_errors, PERCENTILE))
    pred = (errors > threshold).astype(int)
    explained = [float(v) for v in pca.explained_variance_ratio_]
    return errors, yte, pred, threshold, explained, n_features, latent_dim


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    rng = np.random.default_rng(RANDOM_STATE)
    X_train, X_test, y_test = make_detection_dataset()

    models = [
        ("elliptic", "EllipticEnvelope (Fast-MCD)",
         "contamination=0.08, random_state=42",
         EllipticEnvelope(contamination=CONTAMINATION, random_state=RANDOM_STATE)),
        ("iforest", "Isolation Forest",
         "n_estimators=250, contamination=0.08",
         IsolationForest(n_estimators=250, contamination=CONTAMINATION,
                         random_state=RANDOM_STATE, n_jobs=-1)),
        ("lof", "LOF (novelty=True)",
         "n_neighbors=25, novelty=True, contamination=0.08",
         LocalOutlierFactor(n_neighbors=25, novelty=True, contamination=CONTAMINATION)),
        ("ocsvm", "One-Class SVM",
         "kernel=rbf, gamma=scale, nu=0.08",
         OneClassSVM(kernel="rbf", gamma="scale", nu=CONTAMINATION)),
    ]

    detectors = []
    grids = {}
    scores = {}
    preds = {}
    score_hist = {}

    # Grid covering the test-set bounding box (a little padding).
    pad = 0.35
    x_min = float(X_test[:, 0].min() - pad)
    x_max = float(X_test[:, 0].max() + pad)
    y_min = float(X_test[:, 1].min() - pad)
    y_max = float(X_test[:, 1].max() + pad)
    gx = np.linspace(x_min, x_max, GRID_RES)
    gy = np.linspace(y_min, y_max, GRID_RES)
    GX, GY = np.meshgrid(gx, gy)
    G = np.column_stack([GX.ravel(), GY.ravel()])

    for key, name, params, model in models:
        model.fit(X_train)
        pred = score_to_pred(model.predict(X_test))
        raw_test = np.asarray(model.decision_function(X_test), dtype=float)
        raw_grid = np.asarray(model.decision_function(G), dtype=float)
        # Map raw scores to a 0/1 "flagged" grid with the same rule as predict
        # (decision_function sign matches predict for these estimators).
        grid_pred = score_to_pred(model.predict(G))
        # Verified empirically: for all four estimators, predict flags exactly
        # the samples whose decision_function is negative.
        detectors.append(metrics_block(name, key, params, pred, y_test,
                                       score_threshold=0.0))
        grids[key] = [int(v) for v in grid_pred]
        scores[key] = [round(float(v), 5) for v in raw_test]
        preds[key] = [int(v) for v in pred]
        score_hist[key] = histogram(raw_test, y_test)

    # ── PCA experiment ──
    errors, pca_y, pca_pred, threshold, explained, n_feat, latent = run_pca_experiment(rng)
    pca_m = metrics_block(
        "PCA reconstruction error", "pca",
        f"n_components={latent}/{n_feat}, threshold=P{PERCENTILE} of train errors",
        pca_pred, pca_y,
    )
    pca_m["threshold"] = round(threshold, 5)
    pca_m["percentile"] = PERCENTILE
    pca_m["explained_variance_ratio"] = [round(v, 5) for v in explained]
    pca_m["explained_variance_total"] = round(float(np.sum(explained)), 5)
    detectors.append(pca_m)

    n_normal = int((pca_y == 0).sum())
    pca_hist = histogram(errors, pca_y, n_bins=30)

    # ── Figures ──
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    ax = axes[0, 0]
    ax.scatter(X_train[:, 0], X_train[:, 1], s=9, alpha=0.30, label="clean train")
    ax.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1], s=10, alpha=0.45, label="test normal")
    ax.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], s=24, marker="x", label="test anomaly")
    ax.set_title("Synthetic dataset")
    ax.legend(fontsize=8)

    plot_keys = ["iforest", "lof", "ocsvm", "elliptic"]
    plot_pos = [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    name_of = {d["key"]: d["name"] for d in detectors}
    for ax, key in zip(plot_pos, plot_keys):
        p = np.array(preds[key])
        ax.scatter(X_test[p == 0, 0], X_test[p == 0, 1], s=12, alpha=0.45, label="predicted normal")
        ax.scatter(X_test[p == 1, 0], X_test[p == 1, 1], s=26, marker="x", label="flagged")
        m = next(d for d in detectors if d["key"] == key)
        ax.set_title(f"{name_of[key]}  P={m['precision']:.3f} R={m['recall']:.3f}")
        ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.hist(errors[:n_normal], bins=30, alpha=0.7, label="normal")
    ax.hist(errors[n_normal:], bins=25, alpha=0.7, label="anomaly")
    ax.axvline(threshold, linestyle="--", label=f"{PERCENTILE}% train threshold")
    ax.set_title("PCA reconstruction error (12D)")
    ax.set_xlabel("Mean squared reconstruction error")
    ax.legend(fontsize=8)

    for a in axes.flat:
        a.grid(alpha=0.2)
    fig.suptitle("Lesson 9.17 — Other anomaly / novelty detection methods", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    cmp_path = os.path.join(OUT_DIR, "anomaly_comparison.png")
    fig.savefig(cmp_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Precision / recall bar chart (4 detectors + PCA).
    labels = [d["name"] for d in detectors]
    short = ["Elliptic\nEnvelope", "Isolation\nForest", "LOF\n(novelty)", "One-Class\nSVM", "PCA\nrecon. error"]
    prec = [d["precision"] for d in detectors]
    rec = [d["recall"] for d in detectors]
    x = np.arange(len(labels))
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    b1 = ax2.bar(x - 0.18, prec, width=0.36, label="Precision", color="#1f77b4")
    b2 = ax2.bar(x + 0.18, rec, width=0.36, label="Recall", color="#ff7f0e")
    ax2.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    ax2.bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=9)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Score")
    ax2.set_title("Precision vs Recall — 4 detectors (2D) and PCA reconstruction (12D)")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.25)
    fig2.tight_layout()
    met_path = os.path.join(OUT_DIR, "detector_metrics.png")
    fig2.savefig(met_path, dpi=160, bbox_inches="tight")
    plt.close(fig2)

    # ── Terminal-style summary strings (shown in the HTML) ──
    lines = [
        "=== 2D anomaly detection comparison ===",
        f"Clean train: {len(X_train)} | Test: {len(X_test)} | "
        f"Actual anomalies: {int(y_test.sum())}",
        "All models trained on the clean training set; "
        "contamination/nu are illustrative settings.",
        "",
        f"{'Model':31s} {'Precision':>10s} {'Recall':>9s} "
        f"{'TN':>5s} {'FP':>5s} {'FN':>5s} {'TP':>5s}",
    ]
    for d in detectors[:-1]:
        lines.append(
            f"{d['name']:31s} {d['precision']:10.3f} {d['recall']:9.3f} "
            f"{d['tn']:5d} {d['fp']:5d} {d['fn']:5d} {d['tp']:5d}"
        )
    lines += [
        "",
        "=== PCA reconstruction-error experiment (separate 12D dataset) ===",
        f"PCA components: {latent} / {n_feat}",
        "Explained variance ratios: "
        + str([round(v, 3) for v in explained]),
        f"Training-calibrated {PERCENTILE}th percentile threshold: {threshold:.4f}",
        f"Precision: {pca_m['precision']:.3f} | Recall: {pca_m['recall']:.3f}",
        f"TN={pca_m['tn']}, FP={pca_m['fp']}, FN={pca_m['fn']}, TP={pca_m['tp']}",
    ]
    terminal = "\n".join(lines)

    solutions = {
        "meta": {
            "lesson": "9.17",
            "title": "Other Anomaly / Novelty Detection Algorithms",
            "seed": RANDOM_STATE,
            "contamination": CONTAMINATION,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_normal_test": int((y_test == 0).sum()),
            "n_anomaly_test": int((y_test == 1).sum()),
            "grid_res": GRID_RES,
            "grid_extent": [[x_min, x_max], [y_min, y_max]],
            "sklearn_version": sklearn.__version__,
            "dataset": (
                "2 Gaussian modes (700 clean train each) + 500 normal test "
                "and 120 uniform anomalies"
            ),
        },
        "detectors": detectors,
        "grids": grids,
        "points_test": [
            [round(float(x), 5), round(float(y), 5), int(l)]
            for x, y, l in zip(X_test[:, 0], X_test[:, 1], y_test)
        ],
        "points_train": [
            [round(float(x), 5), round(float(y), 5)]
            for x, y in zip(X_train[:, 0], X_train[:, 1])
        ],
        "scores": scores,
        "preds": preds,
        "score_hist": score_hist,
        "pca": {
            "n_features": n_feat,
            "latent_dim": latent,
            "threshold": round(threshold, 5),
            "percentile": PERCENTILE,
            "explained_variance_ratio": [round(v, 5) for v in explained],
            "explained_variance_total": round(float(np.sum(explained)), 5),
            "errors_normal": [round(float(v), 5) for v in errors[:n_normal]],
            "errors_anomaly": [round(float(v), 5) for v in errors[n_normal:]],
            "hist": pca_hist,
            "n_train": 900,
            "n_test": int(len(pca_y)),
        },
        "terminal_output": terminal,
    }

    json_path = os.path.join(HERE, "lesson_9_17_solutions.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(solutions, f, ensure_ascii=False, indent=1)

    size = os.path.getsize(json_path)
    print(f"Saved: lesson_9_17_solutions.json ({size} bytes)")
    print(f"Saved: outputs/{os.path.basename(cmp_path)}")
    print(f"Saved: outputs/{os.path.basename(met_path)}")
    print()
    print(terminal)
    print()
    print("F1 per method:")
    for d in detectors:
        print(f"  {d['name']:31s} F1={d['f1']:.3f} flagged={d['flagged']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
