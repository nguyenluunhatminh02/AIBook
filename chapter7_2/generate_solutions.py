"""Precompute data for Lesson 7.2 — Bagging & Pasting.

Run: python generate_solutions.py

Outputs:
    lesson_7_2_solutions.json  — bagging vs pasting metrics + grids + variance
    outputs/lesson_7_2_metrics.csv
    outputs/01_bagging_vs_pasting.png
    outputs/02_estimators_effect.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import BaggingClassifier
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
    print(f"X={X.shape}, counts={np.bincount(y).tolist()} (noisier: 0.30)")

    rows = []
    for mode, kwargs in [
        ("single_tree", {}),
        ("bagging_n10", dict(n_estimators=10, bootstrap=True)),
        ("bagging_n50", dict(n_estimators=50, bootstrap=True)),
        ("pasting_n50", dict(n_estimators=50, bootstrap=False)),
        ("bagging_maxsamples_0.5", dict(n_estimators=50, bootstrap=True, max_samples=0.5)),
        ("pasting_maxsamples_0.5", dict(n_estimators=50, bootstrap=False, max_samples=0.5)),
    ]:
        if kwargs:
            m = BaggingClassifier(
                estimator=DecisionTreeClassifier(random_state=42),
                random_state=42, **kwargs,
            )
        else:
            m = DecisionTreeClassifier(random_state=42)
        m.fit(Xtr, ytr)
        tr = accuracy_score(ytr, m.predict(Xtr))
        te = accuracy_score(yte, m.predict(Xte))
        rows.append({"config": name if False else None, "mode": mode,
                     "train_acc": round(float(tr), 4), "test_acc": round(float(te), 4)})
        rows[-1]["config"] = mode
        print(f"{mode:<28} train={tr:.3f} test={te:.3f}")

    # variance: 10 independent bagging runs (different seeds) on same split
    runs = []
    for seed in range(10):
        m = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=50, bootstrap=True, random_state=seed,
        ).fit(Xtr, ytr)
        te = accuracy_score(yte, m.predict(Xte))
        runs.append({"seed": seed, "test_acc": round(float(te), 4)})
    accs = [r["test_acc"] for r in runs]
    print(f"\n10 bagging runs: mean={np.mean(accs):.4f} std={np.std(accs):.4f} "
          f"min={min(accs)} max={max(accs)}")
    # single tree runs for comparison
    runs_tree = []
    for seed in range(10):
        m = DecisionTreeClassifier(random_state=seed).fit(Xtr, ytr)
        te = accuracy_score(yte, m.predict(Xte))
        runs_tree.append({"seed": seed, "test_acc": round(float(te), 4)})
    accs_t = [r["test_acc"] for r in runs_tree]
    print(f"10 single-tree runs: mean={np.mean(accs_t):.4f} std={np.std(accs_t):.4f} "
          f"min={min(accs_t)} max={max(accs_t)}")

    # grids for lab (full-data fit)
    x0 = (X[:, 0].min() - 0.4, X[:, 0].max() + 0.4)
    x1 = (X[:, 1].min() - 0.4, X[:, 1].max() + 0.4)
    import copy
    grids = {}
    for mode in ["single_tree", "bagging_n10", "bagging_n50", "pasting_n50"]:
        kwargs = {"single_tree": {}, "bagging_n10": dict(n_estimators=10, bootstrap=True),
                  "bagging_n50": dict(n_estimators=50, bootstrap=True),
                  "pasting_n50": dict(n_estimators=50, bootstrap=False)}[mode]
        if kwargs:
            m = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=42),
                                  random_state=42, **kwargs)
        else:
            m = DecisionTreeClassifier(random_state=42)
        m.fit(X, y)
        grids[mode] = decision_grid(m, x0, x1)

    payload = {
        "meta": {
            "dataset": "make_moons(n_samples=500, noise=0.30, random_state=42)",
            "split": "75/25 stratify, random_state=42",
            "n_samples": 500,
            "grid_res": GRID,
            "grid_extent": [list(x0), list(x1)],
            "bagging_runs_mean": round(float(np.mean(accs)), 4),
            "bagging_runs_std": round(float(np.std(accs)), 4),
            "tree_runs_mean": round(float(np.mean(accs_t)), 4),
            "tree_runs_std": round(float(np.std(accs_t)), 4),
        },
        "comparison": rows,
        "runs_bagging": runs,
        "runs_tree": runs_tree,
        "grids": grids,
        "points": [[round(float(a), 4), round(float(b), 4), int(c)] for a, b, c in zip(X[:, 0], X[:, 1], y)],
    }
    out = HERE / "lesson_7_2_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_2_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("config,train_acc,test_acc\n")
        for r in rows:
            f.write(f"{r['config']},{r['train_acc']},{r['test_acc']}\n")
    print(f"Saved: {csv}")

    # Plot 1: bagging vs pasting comparison
    fig, ax = plt.subplots(figsize=(8, 4.8))
    names = [r["config"] for r in rows]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [r["train_acc"] for r in rows], 0.4, label="train", color="#1f77b4")
    ax.bar(x + 0.2, [r["test_acc"] for r in rows], 0.4, label="test", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0.8, 1.02)
    ax.set_title("Lesson 7.2 — Bagging vs Pasting (Two Moons, noise 0.30)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_bagging_vs_pasting.png", dpi=140)
    plt.close(fig)

    # Plot 2: variance comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].bar(range(10), accs, color="#1f77b4")
    axes[0].axhline(np.mean(accs), color="#d62728", ls="--", label=f"mean {np.mean(accs):.3f}")
    axes[0].set_title(f"Bagging ×50: std={np.std(accs):.4f}")
    axes[0].set_xlabel("seed")
    axes[0].set_ylabel("test acc")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(range(10), accs_t, color="#ff7f0e")
    axes[1].axhline(np.mean(accs_t), color="#d62728", ls="--", label=f"mean {np.mean(accs_t):.3f}")
    axes[1].set_title(f"Single tree: std={np.std(accs_t):.4f}")
    axes[1].set_xlabel("seed")
    axes[1].set_ylabel("test acc")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Lesson 7.2 — 10 runs: bagging ổn định hơn cây đơn bao nhiêu?")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_estimators_effect.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
