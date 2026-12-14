"""Precompute data for Lesson 7.1 — Voting Classifiers.

Run: python generate_solutions.py

Outputs:
    lesson_7_1_solutions.json  — hold-out metrics + precomputed decision grids
                                 (browser renders grid, no .fit())
    outputs/lesson_7_1_metrics.csv
    outputs/01_voting_comparison.png
    outputs/02_hard_vs_soft.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
GRID = 120  # grid resolution for precomputed decision regions


def decision_grid(model, x0, x1, res=GRID) -> list[int]:
    xx, yy = np.meshgrid(
        np.linspace(x0[0], x0[1], res), np.linspace(x1[0], x1[1], res)
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    return [int(v) for v in Z]


def main() -> None:
    X, y = make_moons(n_samples=300, noise=0.20, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("=== DATASET ===")
    print(f"X={X.shape}, counts={np.bincount(y).tolist()}")

    # Four base classifiers (scaled where needed)
    models = {
        "log_reg": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "svc": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=5, probability=True, random_state=42)),
        "rf": RandomForestClassifier(n_estimators=100, random_state=42),
        "gnb": GaussianNB(),
    }
    for m in models.values():
        m.fit(Xtr, ytr)

    # Hard & soft voting over the same 4
    hard = VotingClassifier(
        estimators=list(models.items()), voting="hard"
    ).fit(Xtr, ytr)
    soft = VotingClassifier(
        estimators=list(models.items()), voting="soft"
    ).fit(Xtr, ytr)

    rows = []
    for name, m in list(models.items()) + [("hard_voting", hard), ("soft_voting", soft)]:
        tr = accuracy_score(ytr, m.predict(Xtr))
        te = accuracy_score(yte, m.predict(Xte))
        rows.append({"model": name, "train_acc": round(float(tr), 4), "test_acc": round(float(te), 4)})
        print(f"{name:<14} train={tr:.3f} test={te:.3f}")

    # Decision grids for lab (full data fit for nicer regions)
    full_models = {k: type(v)(**v.get_params()) if False else None for k, v in models.items()}
    # simpler: refit clones on all data
    def clone_fit(est):
        import copy
        e = copy.deepcopy(est)
        e.fit(X, y)
        return e

    grid_models = {k: clone_fit(v) for k, v in models.items()}
    grid_models["hard_voting"] = clone_fit(hard)
    grid_models["soft_voting"] = clone_fit(soft)

    x0 = (X[:, 0].min() - 0.4, X[:, 0].max() + 0.4)
    x1 = (X[:, 1].min() - 0.4, X[:, 1].max() + 0.4)
    grids = {k: decision_grid(m, x0, x1) for k, m in grid_models.items()}
    print(f"grids: {len(grids)} x {GRID}x{GRID}")

    # Soft voting probabilities on a few demo points
    demo_idx = [0, 120, 250]
    soft_proba = [
        [round(float(v), 4) for v in soft.predict_proba(X[i : i + 1])[0]]
        for i in demo_idx
    ]
    demo = [
        {"features": [round(float(v), 3) for v in X[i]], "label": int(y[i]),
         "soft_proba": soft_proba[k], "soft_pred": int(soft.predict(X[i : i + 1])[0])}
        for k, i in enumerate(demo_idx)
    ]

    payload = {
        "meta": {
            "dataset": "make_moons(n_samples=300, noise=0.20, random_state=42)",
            "split": "75/25 stratify, random_state=42",
            "n_samples": 300,
            "grid_res": GRID,
            "grid_extent": [list(x0), list(x1)],
            "base_models": ["log_reg", "svc", "rf", "gnb"],
        },
        "comparison": rows,
        "grids": grids,
        "points": [[round(float(a), 4), round(float(b), 4), int(c)] for a, b, c in zip(X[:, 0], X[:, 1], y)],
        "demo": demo,
    }
    out = HERE / "lesson_7_1_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_1_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("model,train_acc,test_acc\n")
        for r in rows:
            f.write(f"{r['model']},{r['train_acc']},{r['test_acc']}\n")
    print(f"Saved: {csv}")

    # Plot 1: comparison bars
    fig, ax = plt.subplots(figsize=(8, 4.8))
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [r["train_acc"] for r in rows], 0.4, label="train", color="#1f77b4")
    ax.bar(x + 0.2, [r["test_acc"] for r in rows], 0.4, label="test", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0.8, 1.02)
    ax.set_title("Lesson 7.1 — 4 base classifiers vs hard/soft voting (Two Moons)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_voting_comparison.png", dpi=140)
    plt.close(fig)

    # Plot 2: boundary comparison hard vs soft (visualize from grids)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ext = [x0[0], x0[1], x1[0], x1[1]]
    for ax, key, title in [
        (axes[0], "hard_voting", "Hard voting (majority)"),
        (axes[1], "soft_voting", "Soft voting (avg probability)"),
    ]:
        Z = np.array(grids[key]).reshape(GRID, GRID)
        ax.contourf(xx := np.linspace(x0[0], x0[1], GRID),
                    np.linspace(x1[0], x1[1], GRID), Z, alpha=0.3, cmap=plt.cm.coolwarm)
        for cls, color in zip(range(2), ["#1f77b4", "#ff7f0e"]):
            mask = y == cls
            ax.scatter(X[mask, 0], X[mask, 1], c=color, s=14, edgecolors="white", linewidths=0.3)
        ax.set_title(title)
        ax.set_xlabel("feature 0")
        ax.set_ylabel("feature 1")
    fig.suptitle("Lesson 7.1 — Hard vs Soft voting decision regions")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_hard_vs_soft.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
