"""Precompute data for Lesson 7.5 — Random Forest.

Run: python generate_solutions.py

Outputs:
    lesson_7_5_solutions.json  — RF vs tree, n_estimators sweep, feature importance,
                                 one sample tree for browser rendering
    outputs/lesson_7_5_metrics.csv
    outputs/01_rf_vs_tree.png
    outputs/02_n_estimators_sweep.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent


def tree_to_dict(tree, feature_names) -> dict:
    t = tree.tree_

    def build(i: int) -> dict:
        if t.children_left[i] == -1:
            frac = t.value[i][0]
            n = int(t.n_node_samples[i])
            counts = [int(round(float(v) * n)) for v in frac]
            return {
                "leaf": True,
                "n_samples": n,
                "impurity": float(t.impurity[i]),
                "counts": counts,
                "proba": [round(float(v), 6) for v in frac],
                "pred": int(np.argmax(frac)),
            }
        return {
            "leaf": False,
            "feature": feature_names[t.feature[i]],
            "feature_idx": int(t.feature[i]),
            "threshold": round(float(t.threshold[i]), 4),
            "n_samples": int(t.n_node_samples[i]),
            "impurity": float(t.impurity[i]),
            "left": build(int(t.children_left[i])),
            "right": build(int(t.children_right[i])),
        }

    return build(0)


def main() -> None:
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)
    class_names = list(data.target_names)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("=== DATASET ===")
    print(f"X={X.shape}, classes={class_names}, counts={np.bincount(y).tolist()}")

    tree = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42).fit(Xtr, ytr)
    rows = [
        {
            "model": "single_tree",
            "train_acc": round(float(accuracy_score(ytr, tree.predict(Xtr))), 4),
            "test_acc": round(float(accuracy_score(yte, tree.predict(Xte))), 4),
            "depth": int(tree.get_depth()),
            "leaves": int(tree.get_n_leaves()),
        },
        {
            "model": "random_forest_100",
            "train_acc": round(float(accuracy_score(ytr, rf.predict(Xtr))), 4),
            "test_acc": round(float(accuracy_score(yte, rf.predict(Xte))), 4),
            "depth": int(round(np.mean([t.get_depth() for t in rf.estimators_]))),
            "leaves": int(round(np.mean([t.get_n_leaves() for t in rf.estimators_]))),
        },
    ]
    for r in rows:
        print(f"{r['model']:<20} train={r['train_acc']} test={r['test_acc']} "
              f"depth={r['depth']} leaves={r['leaves']}")
    oob = float(rf.oob_score_)
    print(f"RF oob_score={oob:.4f}")

    # n_estimators sweep
    sweep = []
    for n in [1, 5, 10, 20, 50, 100, 200, 500]:
        m = RandomForestClassifier(n_estimators=n, random_state=42).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        sweep.append({"n_estimators": n, "train_acc": round(tr, 4), "test_acc": round(te, 4)})
        print(f"n_est={n:<4} train={tr:.3f} test={te:.3f}")

    # Feature importance (RF on full data)
    rf_full = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    imp = [round(float(v), 4) for v in rf_full.feature_importances_]
    order = np.argsort(imp)[::-1][:10]
    print("\nTop 10 features (RF importance):")
    for i in order:
        print(f"  {feature_names[i]:<28} {imp[i]:.4f}")

    # Sample tree (shallow, for browser SVG)
    rf_small = RandomForestClassifier(
        n_estimators=10, max_depth=4, random_state=42
    ).fit(X, y)
    sample = rf_small.estimators_[0]

    payload = {
        "meta": {
            "dataset": "breast_cancer",
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "features": feature_names,
            "class_names": class_names,
            "split": "75/25 stratify, random_state=42",
            "rf_oob_score": round(oob, 4),
        },
        "comparison": rows,
        "n_estimators_sweep": sweep,
        "feature_importance": {"features": feature_names, "importance": imp},
        "sample_tree": {
            "n_estimators": 10,
            "max_depth": 4,
            "tree_depth": int(sample.get_depth()),
            "n_leaves": int(sample.get_n_leaves()),
            "tree": tree_to_dict(sample, feature_names),
        },
    }
    out = HERE / "lesson_7_5_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_5_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("model,train_acc,test_acc,depth,leaves\n")
        for r in rows:
            f.write(f"{r['model']},{r['train_acc']},{r['test_acc']},{r['depth']},{r['leaves']}\n")
        f.write("\nn_estimators,train_acc,test_acc\n")
        for r in sweep:
            f.write(f"{r['n_estimators']},{r['train_acc']},{r['test_acc']}\n")
    print(f"Saved: {csv}")

    # Plot 1: RF vs single tree
    fig, ax = plt.subplots(figsize=(7, 4.6))
    names = [r["model"] for r in rows]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [r["train_acc"] for r in rows], 0.4, label="train", color="#1f77b4")
    ax.bar(x + 0.2, [r["test_acc"] for r in rows], 0.4, label="test", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.9, 1.02)
    ax.set_title("Lesson 7.5 — Single tree vs Random Forest (breast cancer)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_rf_vs_tree.png", dpi=140)
    plt.close(fig)

    # Plot 2: n_estimators sweep
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot([r["n_estimators"] for r in sweep],
            [r["train_acc"] for r in sweep], "o-", label="train", color="#1f77b4")
    ax.plot([r["n_estimators"] for r in sweep],
            [r["test_acc"] for r in sweep], "s-", label="test", color="#ff7f0e", linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("n_estimators (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.9, 1.02)
    ax.set_title("Lesson 7.5 — More trees helps, but plateaus")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_n_estimators_sweep.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
