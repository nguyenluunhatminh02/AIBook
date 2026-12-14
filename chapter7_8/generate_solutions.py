"""Precompute data for Lesson 7.8 — Gradient Boosting.

Run: python generate_solutions.py

Outputs:
    lesson_7_8_solutions.json  — n_estimators / lr / depth / subsample sweeps + grids
    outputs/lesson_7_8_metrics.csv
    outputs/01_gb_n_estimators.png
    outputs/02_gb_max_depth.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
GRID = 120


def decision_grid(model, x0, x1, res=GRID) -> list[int]:
    xx, yy = np.meshgrid(np.linspace(x0[0], x0[1], res), np.linspace(x1[0], x1[1], res))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    return [int(v) for v in Z]


def main() -> None:
    X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("=== DATASET ===")
    print(f"X={X.shape}, counts={np.bincount(y).tolist()}")

    # n_estimators sweep (lr=0.1, depth=3)
    sweep = []
    for n in [10, 25, 50, 100, 200, 500]:
        m = GradientBoostingClassifier(
            n_estimators=n, learning_rate=0.1, max_depth=3, random_state=42
        ).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        sweep.append({"n_estimators": n, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"n_est={n:<4} train={tr:.3f} test={te:.3f}")

    # learning_rate sweep
    lr_sweep = []
    for lr in [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]:
        m = GradientBoostingClassifier(
            n_estimators=100, learning_rate=lr, max_depth=3, random_state=42
        ).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        lr_sweep.append({"learning_rate": lr, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"lr={lr:<5} train={tr:.3f} test={te:.3f}")

    # max_depth sweep
    depth_sweep = []
    for d in [1, 2, 3, 4, 5, 7]:
        m = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=d, random_state=42
        ).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        depth_sweep.append({"max_depth": d, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"depth={d:<2} train={tr:.3f} test={te:.3f}")

    # subsample sweep
    subsample_sweep = []
    for s in [0.5, 0.7, 0.8, 1.0]:
        m = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, subsample=s, random_state=42
        ).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        subsample_sweep.append({"subsample": s, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"subsample={s:<4} train={tr:.3f} test={te:.3f}")

    # Grids for lab
    x0 = (X[:, 0].min() - 0.4, X[:, 0].max() + 0.4)
    x1 = (X[:, 1].min() - 0.4, X[:, 1].max() + 0.4)
    grids = {}
    for n in [10, 100, 500]:
        m = GradientBoostingClassifier(
            n_estimators=n, learning_rate=0.1, max_depth=3, random_state=42
        ).fit(X, y)
        grids[f"n{n}"] = decision_grid(m, x0, x1)

    # Feature importance (n=100)
    m_full = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
    ).fit(X, y)
    feature_importances = [round(float(v), 4) for v in m_full.feature_importances_]

    payload = {
        "meta": {
            "dataset": "make_moons(n_samples=500, noise=0.30, random_state=42)",
            "split": "75/25 stratify, random_state=42",
            "n_samples": 500,
            "grid_res": GRID,
            "grid_extent": [list(x0), list(x1)],
        },
        "n_estimators_sweep": sweep,
        "learning_rate_sweep": lr_sweep,
        "max_depth_sweep": depth_sweep,
        "subsample_sweep": subsample_sweep,
        "grids": grids,
        "feature_importances": feature_importances,
        "points": [[round(float(a), 4), round(float(b), 4), int(c)]
                   for a, b, c in zip(X[:, 0], X[:, 1], y)],
    }
    out = HERE / "lesson_7_8_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_8_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("n_estimators,train_acc,test_acc\n")
        for r in sweep:
            f.write(f"{r['n_estimators']},{r['train_acc']},{r['test_acc']}\n")
        f.write("\nlearning_rate,train_acc,test_acc\n")
        for r in lr_sweep:
            f.write(f"{r['learning_rate']},{r['train_acc']},{r['test_acc']}\n")
        f.write("\nmax_depth,train_acc,test_acc\n")
        for r in depth_sweep:
            f.write(f"{r['max_depth']},{r['train_acc']},{r['test_acc']}\n")
        f.write("\nsubsample,train_acc,test_acc\n")
        for r in subsample_sweep:
            f.write(f"{r['subsample']},{r['train_acc']},{r['test_acc']}\n")
    print(f"Saved: {csv}")

    # Plot 1: n_estimators
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot([r["n_estimators"] for r in sweep],
            [r["train_acc"] for r in sweep], "o-", label="train", color="#1f77b4")
    ax.plot([r["n_estimators"] for r in sweep],
            [r["test_acc"] for r in sweep], "s-", label="test", color="#ff7f0e", linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("n_estimators (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.7, 1.02)
    ax.set_title("Lesson 7.8 — Gradient Boosting: n_estimators (lr=0.1, depth=3)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_gb_n_estimators.png", dpi=140)
    plt.close(fig)

    # Plot 2: max_depth
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot([r["max_depth"] for r in depth_sweep],
            [r["train_acc"] for r in depth_sweep], "o-", label="train", color="#1f77b4")
    ax.plot([r["max_depth"] for r in depth_sweep],
            [r["test_acc"] for r in depth_sweep], "s-", label="test", color="#ff7f0e", linewidth=2)
    ax.set_xlabel("max_depth")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.7, 1.02)
    ax.set_title("Lesson 7.8 — Gradient Boosting: max_depth (n=100, lr=0.1)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_gb_max_depth.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
