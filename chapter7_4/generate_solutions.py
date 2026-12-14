"""Precompute data for Lesson 7.4 — Random Subspaces & Random Patches.

Run: python generate_solutions.py

Outputs:
    lesson_7_4_solutions.json
    outputs/lesson_7_4_metrics.csv
    outputs/01_subspaces_patches.png
    outputs/02_max_features_effect.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent


def main() -> None:
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("=== DATASET ===")
    print(f"X={X.shape}, counts={np.bincount(y).tolist()}")

    rows = []
    configs = [
        ("bagging_full", dict(bootstrap=True, max_features=1.0)),
        ("subspace_0.5", dict(bootstrap=True, max_features=0.5)),
        ("subspace_0.25", dict(bootstrap=True, max_features=0.25)),
        ("pasting_full", dict(bootstrap=False, max_features=1.0)),
        ("patches_0.5", dict(bootstrap=False, max_features=0.5)),
        ("patches_0.25", dict(bootstrap=False, max_features=0.25)),
    ]
    for name, kwargs in configs:
        m = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=50,
            random_state=42,
            **kwargs,
        ).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        rows.append({"config": name, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"{name:<18} train={tr:.3f} test={te:.3f}")

    # max_features sweep
    mf_sweep = []
    for mf in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        m = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=50,
            bootstrap=True,
            max_features=mf,
            random_state=42,
        ).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        mf_sweep.append({"max_features": mf, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"max_features={mf:<4} train={tr:.3f} test={te:.3f}")

    payload = {
        "meta": {
            "dataset": "breast_cancer",
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "features": feature_names,
            "split": "75/25 stratify, random_state=42",
        },
        "comparison": rows,
        "max_features_sweep": mf_sweep,
    }
    out = HERE / "lesson_7_4_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_4_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("config,train_acc,test_acc\n")
        for r in rows:
            f.write(f"{r['config']},{r['train_acc']},{r['test_acc']}\n")
        f.write("\nmax_features,train_acc,test_acc\n")
        for r in mf_sweep:
            f.write(f"{r['max_features']},{r['train_acc']},{r['test_acc']}\n")
    print(f"Saved: {csv}")

    # Plot 1: 6 configs
    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = [r["config"] for r in rows]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [r["train_acc"] for r in rows], 0.4, label="train", color="#1f77b4")
    ax.bar(x + 0.2, [r["test_acc"] for r in rows], 0.4, label="test", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0.85, 1.02)
    ax.set_title("Lesson 7.4 — Bagging / Subspaces / Patches (breast cancer)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_subspaces_patches.png", dpi=140)
    plt.close(fig)

    # Plot 2: max_features sweep
    fig, ax = plt.subplots(figsize=(8, 4.8))
    mfs = [r["max_features"] for r in mf_sweep]
    ax.plot(mfs, [r["train_acc"] for r in mf_sweep], "o-", label="train", color="#1f77b4")
    ax.plot(mfs, [r["test_acc"] for r in mf_sweep], "s-", label="test", color="#ff7f0e", linewidth=2)
    ax.set_xlabel("max_features (fraction of 30 features)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.85, 1.02)
    ax.set_title("Lesson 7.4 — Effect of max_features on bagging (random subspace)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_max_features_effect.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
