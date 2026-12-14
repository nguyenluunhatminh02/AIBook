"""Precompute data for Lesson 7.10 — Stacking & Ensemble Comparison.

Run: python generate_solutions.py

Outputs:
    lesson_7_10_solutions.json
    outputs/lesson_7_10_metrics.csv
    outputs/01_ensemble_comparison.png
    outputs/02_stacking_architecture.png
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
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent


def main() -> None:
    X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("=== DATASET ===")
    print(f"X={X.shape}, counts={np.bincount(y).tolist()}")

    # Define base learners
    base_learners = {
        "log_reg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "svc_rbf": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=5, probability=True, random_state=42)),
        "rf": RandomForestClassifier(n_estimators=100, random_state=42),
        "gb": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "tree": DecisionTreeClassifier(random_state=42),
    }
    # Fit all base learners
    for m in base_learners.values():
        m.fit(Xtr, ytr)

    # Individual scores
    rows = []
    for name, m in base_learners.items():
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        rows.append({"model": name, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"{name:<12} train={tr:.3f} test={te:.3f}")

    # Hard voting ensemble
    hard_voting = VotingClassifier(
        estimators=list(base_learners.items()), voting="hard"
    ).fit(Xtr, ytr)
    hv_tr = float(accuracy_score(ytr, hard_voting.predict(Xtr)))
    hv_te = float(accuracy_score(yte, hard_voting.predict(Xte)))
    rows.append({"model": "hard_voting", "train_acc": round(hv_tr, 4), "test_acc": round(hv_te, 4)})
    print(f"hard_voting  train={hv_tr:.3f} test={hv_te:.3f}")

    # Soft voting ensemble
    soft_voting = VotingClassifier(
        estimators=list(base_learners.items()), voting="soft"
    ).fit(Xtr, ytr)
    sv_tr = float(accuracy_score(ytr, soft_voting.predict(Xtr)))
    sv_te = float(accuracy_score(yte, soft_voting.predict(Xte)))
    rows.append({"model": "soft_voting", "train_acc": round(sv_tr, 4), "test_acc": round(sv_te, 4)})
    print(f"soft_voting  train={sv_tr:.3f} test={sv_te:.3f}")

    # Stacking ensemble
    stacking = StackingClassifier(
        estimators=[
            ("rf", base_learners["rf"]),
            ("gb", base_learners["gb"]),
            ("svc", base_learners["svc_rbf"]),
        ],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
        stack_method="predict_proba",
        n_jobs=-1,
    ).fit(Xtr, ytr)
    st_tr = float(accuracy_score(ytr, stacking.predict(Xtr)))
    st_te = float(accuracy_score(yte, stacking.predict(Xte)))
    rows.append({"model": "stacking", "train_acc": round(st_tr, 4), "test_acc": round(st_te, 4)})
    print(f"stacking     train={st_tr:.3f} test={st_te:.3f}")

    # Bagging of GB
    bag_gb = BaggingClassifier(
        estimator=GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_depth=3, random_state=42),
        n_estimators=10,
        random_state=42,
    ).fit(Xtr, ytr)
    bg_tr = float(accuracy_score(ytr, bag_gb.predict(Xtr)))
    bg_te = float(accuracy_score(yte, bag_gb.predict(Xte)))
    rows.append({"model": "bagged_gb", "train_acc": round(bg_tr, 4), "test_acc": round(bg_te, 4)})
    print(f"bagged_gb    train={bg_tr:.3f} test={bg_te:.3f}")

    # Sort by test accuracy
    rows.sort(key=lambda r: r["test_acc"], reverse=True)
    print("\n=== RANKING ===")
    for i, r in enumerate(rows, 1):
        print(f"{i}. {r['model']:<12} test={r['test_acc']:.4f}")

    payload = {
        "meta": {
            "dataset": "make_moons(n_samples=500, noise=0.30, random_state=42)",
            "split": "75/25 stratify, random_state=42",
            "n_samples": 500,
            "base_learners": list(base_learners.keys()),
        },
        "comparison": rows,
    }
    out = HERE / "lesson_7_10_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_10_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("model,train_acc,test_acc\n")
        for r in rows:
            f.write(f"{r['model']},{r['train_acc']},{r['test_acc']}\n")
    print(f"Saved: {csv}")

    # Plot 1: All models comparison
    fig, ax = plt.subplots(figsize=(10, 5.5))
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    ax.barh(x, [r["test_acc"] for r in rows], color="#1f77b4")
    ax.set_yticks(x)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Test accuracy")
    ax.set_xlim(0.85, 1.0)
    ax.set_title("Lesson 7.10 — Ensemble methods compared (Two Moons, noise 0.30)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_ensemble_comparison.png", dpi=140)
    plt.close(fig)

    # Plot 2: Train vs Test gap
    fig, ax = plt.subplots(figsize=(10, 5.5))
    train_bars = [r["train_acc"] for r in rows]
    test_bars = [r["test_acc"] for r in rows]
    width = 0.35
    ax.bar(x - width/2, train_bars, width, label="train", color="#1f77b4")
    ax.bar(x + width/2, test_bars, width, label="test", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0.85, 1.02)
    ax.set_title("Lesson 7.10 — Train/Test gap: which ensemble overfits least?")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_stacking_architecture.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
