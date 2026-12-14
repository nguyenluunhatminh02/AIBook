"""Precompute data for Lesson 7.3 — Out-of-Bag Evaluation.

Run: python generate_solutions.py

Outputs:
    lesson_7_3_solutions.json
    outputs/lesson_7_3_metrics.csv
    outputs/01_oob_vs_test.png
    outputs/02_oob_convergence.png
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


def main() -> None:
    X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("=== DATASET ===")
    print(f"X={X.shape}, counts={np.bincount(y).tolist()}")

    # OOB score vs n_estimators
    n_est_list = [5, 10, 20, 50, 100, 200, 500]
    rows = []
    for n in n_est_list:
        m = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=n,
            bootstrap=True,
            oob_score=True,
            random_state=42,
        ).fit(Xtr, ytr)
        oob = float(m.oob_score_)
        te = float(accuracy_score(yte, m.predict(Xte)))
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        rows.append({
            "n_estimators": n,
            "oob": round(oob, 4),
            "test": round(te, 4),
            "train": round(tr, 4),
        })
        print(f"n_est={n:<4} oob={oob:.4f} test={te:.4f} train={tr:.4f}")

    # OOB vs test across noise levels
    noise_comparison = []
    for noise in [0.05, 0.15, 0.30, 0.45]:
        Xn, yn = make_moons(n_samples=500, noise=noise, random_state=42)
        Xtrn, Xten, ytrn, yten = train_test_split(
            Xn, yn, test_size=0.25, random_state=42, stratify=yn
        )
        m = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            n_estimators=100,
            bootstrap=True,
            oob_score=True,
            random_state=42,
        ).fit(Xtrn, ytrn)
        oob = float(m.oob_score_)
        te = float(accuracy_score(yten, m.predict(Xten)))
        noise_comparison.append({
            "noise": noise,
            "oob": round(oob, 4),
            "test": round(te, 4),
            "gap": round(oob - te, 4),
        })
        print(f"noise={noise:<4} oob={oob:.4f} test={te:.4f} gap={oob - te:+.4f}")

    # Bootstrap math: expected unique samples per estimator
    n_train = len(Xtr)
    expected_unique = n_train * (1 - (1 - 1 / n_train) ** n_train)
    ratio = expected_unique / n_train
    print(f"\nBootstrap: each estimator sees ~{expected_unique:.1f}/{n_train} "
          f"unique samples ({ratio * 100:.1f}%), OOB ~{(1 - ratio) * 100:.1f}%")

    payload = {
        "meta": {
            "dataset": "make_moons(n_samples=500, noise=0.30, random_state=42)",
            "split": "75/25 stratify, random_state=42",
            "n_samples": 500,
            "n_train": n_train,
            "bootstrap_ratio": round(float(ratio), 4),
            "oob_ratio": round(float(1 - ratio), 4),
        },
        "n_estimators_sweep": rows,
        "noise_comparison": noise_comparison,
    }
    out = HERE / "lesson_7_3_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_3_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("n_estimators,oob,test,train\n")
        for r in rows:
            f.write(f"{r['n_estimators']},{r['oob']},{r['test']},{r['train']}\n")
        f.write("\nnoise,oob,test,gap\n")
        for r in noise_comparison:
            f.write(f"{r['noise']},{r['oob']},{r['test']},{r['gap']}\n")
    print(f"Saved: {csv}")

    # Plot 1: OOB vs test vs train as n_estimators grows
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ns = [r["n_estimators"] for r in rows]
    ax.plot(ns, [r["train"] for r in rows], "o-", label="train", color="#2ca02c")
    ax.plot(ns, [r["oob"] for r in rows], "s-", label="OOB", color="#1f77b4", linewidth=2)
    ax.plot(ns, [r["test"] for r in rows], "^-", label="test", color="#ff7f0e")
    ax.set_xscale("log")
    ax.set_xlabel("n_estimators (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.7, 1.02)
    ax.set_title("Lesson 7.3 — OOB tracks test accuracy without a validation set")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_oob_vs_test.png", dpi=140)
    plt.close(fig)

    # Plot 2: OOB vs test across noise levels
    fig, ax = plt.subplots(figsize=(8, 4.8))
    noises = [r["noise"] for r in noise_comparison]
    x = np.arange(len(noises))
    ax.bar(x - 0.2, [r["oob"] for r in noise_comparison], 0.4, label="OOB", color="#1f77b4")
    ax.bar(x + 0.2, [r["test"] for r in noise_comparison], 0.4, label="test", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([f"noise={n}" for n in noises])
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Lesson 7.3 — OOB ≈ test across noise levels (no validation needed)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_oob_convergence.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
