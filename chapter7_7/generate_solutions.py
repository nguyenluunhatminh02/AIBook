"""Precompute data for Lesson 7.7 — AdaBoost.

Run: python generate_solutions.py

Outputs:
    lesson_7_7_solutions.json  — n_estimators / learning_rate / base-depth sweeps + grids
    outputs/lesson_7_7_metrics.csv
    outputs/01_adaboost_n_estimators.png
    outputs/02_learning_rate_effect.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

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

    def make_adaboost(n, lr=1.0, depth=1):
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=depth, random_state=42),
            n_estimators=n,
            learning_rate=lr,
            random_state=42,
        )

    # n_estimators sweep
    sweep = []
    for n in [5, 10, 20, 50, 100, 200, 500]:
        m = make_adaboost(n).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        sweep.append({"n_estimators": n, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"n_est={n:<4} train={tr:.3f} test={te:.3f}")

    # learning_rate sweep
    lr_sweep = []
    for lr in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]:
        m = make_adaboost(100, lr=lr).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        lr_sweep.append({"learning_rate": lr, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"lr={lr:<5} train={tr:.3f} test={te:.3f}")

    # base estimator depth
    depth_sweep = []
    for d in [1, 2, 3, 5, None]:
        m = make_adaboost(50, depth=d).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        label = "None" if d is None else str(d)
        depth_sweep.append({"max_depth": label, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"base_depth={label:<5} train={tr:.3f} test={te:.3f}")

    # Grids for lab (full-data fit)
    x0 = (X[:, 0].min() - 0.4, X[:, 0].max() + 0.4)
    x1 = (X[:, 1].min() - 0.4, X[:, 1].max() + 0.4)
    grids = {}
    for n in [5, 50, 200]:
        m = make_adaboost(n).fit(X, y)
        grids[f"n{n}"] = decision_grid(m, x0, x1)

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
        "base_depth_sweep": depth_sweep,
        "grids": grids,
        "points": [[round(float(a), 4), round(float(b), 4), int(c)]
                   for a, b, c in zip(X[:, 0], X[:, 1], y)],
    }
    out = HERE / "lesson_7_7_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_7_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("n_estimators,train_acc,test_acc\n")
        for r in sweep:
            f.write(f"{r['n_estimators']},{r['train_acc']},{r['test_acc']}\n")
        f.write("\nlearning_rate,train_acc,test_acc\n")
        for r in lr_sweep:
            f.write(f"{r['learning_rate']},{r['train_acc']},{r['test_acc']}\n")
        f.write("\nbase_max_depth,train_acc,test_acc\n")
        for r in depth_sweep:
            f.write(f"{r['max_depth']},{r['train_acc']},{r['test_acc']}\n")
    print(f"Saved: {csv}")

    # Plot 1: n_estimators sweep
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot([r["n_estimators"] for r in sweep],
            [r["train_acc"] for r in sweep], "o-", label="train", color="#1f77b4")
    ax.plot([r["n_estimators"] for r in sweep],
            [r["test_acc"] for r in sweep], "s-", label="test", color="#ff7f0e", linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("n_estimators (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.7, 1.02)
    ax.set_title("Lesson 7.7 — AdaBoost: more estimators, better (until overfit)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_adaboost_n_estimators.png", dpi=140)
    plt.close(fig)

    # Plot 2: learning_rate effect
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot([r["learning_rate"] for r in lr_sweep],
            [r["train_acc"] for r in lr_sweep], "o-", label="train", color="#1f77b4")
    ax.plot([r["learning_rate"] for r in lr_sweep],
            [r["test_acc"] for r in lr_sweep], "s-", label="test", color="#ff7f0e", linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("learning_rate (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.7, 1.02)
    ax.set_title("Lesson 7.7 — Learning rate: too high overfits, too low underfits")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_learning_rate_effect.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
