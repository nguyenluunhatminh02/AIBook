"""Precompute data for Lesson 6.6 — Trees in Practice.

Run:
    python generate_solutions.py

Outputs:
    lesson_6_6_solutions.json   — feature importance, model comparison
                                  (tree vs logistic vs SVM vs kNN), pipeline demo
    outputs/lesson_6_6_metrics.csv
    outputs/01_feature_importance.png
    outputs/02_model_comparison.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent


def tree_to_dict(tree, feature_names) -> dict:
    t = tree.tree_

    def build(i: int) -> dict:
        if t.children_left[i] == -1:
            frac = t.value[i][0]
            n = int(t.n_node_samples[i])
            counts = [int(round(v * n)) for v in frac]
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
    # ── Wine dataset: 13 features, harder than Iris ──
    wine = load_wine()
    X = wine.data
    y = wine.target
    features = list(wine.feature_names)
    classes = list(wine.target_names)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    print("=== WINE DATASET ===")
    print(f"X={X.shape}, classes={classes}, counts={np.bincount(y).tolist()}")

    # ── Model comparison ──
    models = {
        "DecisionTree (max_depth=None)": DecisionTreeClassifier(random_state=42),
        "DecisionTree (max_depth=3)": DecisionTreeClassifier(max_depth=3, random_state=42),
        "LogisticRegression + Scale": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)
        ),
        "SVM (RBF, scaled)": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
        "kNN (k=5, scaled)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "RandomForest (100 trees)": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    rows = []
    print(f"\n{'Model':<36}{'train':>8}{'test':>8}{'fit_ms':>9}")
    for name, m in models.items():
        t0 = time.perf_counter()
        m.fit(Xtr, ytr)
        fit_ms = (time.perf_counter() - t0) * 1000
        tr = accuracy_score(ytr, m.predict(Xtr))
        te = accuracy_score(yte, m.predict(Xte))
        rows.append(
            {
                "model": name,
                "train_acc": round(float(tr), 4),
                "test_acc": round(float(te), 4),
                "fit_ms": round(fit_ms, 3),
            }
        )
        print(f"{name:<36}{tr:>8.3f}{te:>8.3f}{fit_ms:>9.2f}")

    # ── Feature importance (tree vs random forest) ──
    tree_full = DecisionTreeClassifier(random_state=42).fit(X, y)
    rf_full = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    tree_imp = [round(float(v), 4) for v in tree_full.feature_importances_]
    rf_imp = [round(float(v), 4) for v in rf_full.feature_importances_]

    # top features by tree importance
    order = np.argsort(tree_imp)[::-1]
    print("\nTop 5 features by tree importance:")
    for i in order[:5]:
        print(f"  {features[i]:<28} tree={tree_imp[i]:.3f}  rf={rf_imp[i]:.3f}")

    # ── Single tree for browser rendering (max_depth=3 for interpretability) ──
    tree3 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X, y)
    tree3_dict = tree_to_dict(tree3, features)

    # ── Missing-value / scaling sanity: tree accuracy WITHOUT scaling = same ──
    tree_noscale = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr)
    tree_scaled = make_pipeline(
        StandardScaler(), DecisionTreeClassifier(random_state=42)
    ).fit(Xtr, ytr)
    same = accuracy_score(yte, tree_noscale.predict(Xte)) == accuracy_score(
        yte, tree_scaled.predict(Xte)
    )
    print(f"\nTree accuracy identical with/without StandardScaler? {same}")
    print(f"  (scaling does not change order of thresholds for trees)")

    payload = {
        "meta": {
            "dataset": "wine",
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "features": features,
            "class_names": classes,
            "split": "75/25 stratify, random_state=42",
            "tree_scale_invariant": bool(same),
            "best_test_acc": max(r["test_acc"] for r in rows),
        },
        "comparison": rows,
        "importance": {
            "features": features,
            "tree": tree_imp,
            "random_forest": rf_imp,
        },
        "tree_depth3": {
            "train_acc": round(float(tree3.score(X, y)), 4),
            "tree_depth": int(tree3.get_depth()),
            "n_leaves": int(tree3.get_n_leaves()),
            "tree": tree3_dict,
        },
        "points_2d": [
            # first 2 features for optional scatter
            [round(float(X[i, 0]), 4), round(float(X[i, 1]), 4), int(y[i])]
            for i in range(len(X))
        ],
    }
    out = HERE / "lesson_6_6_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_6_6_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("model,train_acc,test_acc,fit_ms\n")
        for r in rows:
            f.write(f"{r['model']},{r['train_acc']},{r['test_acc']},{r['fit_ms']}\n")
    print(f"Saved: {csv}")

    # ── Plot 1: feature importance comparison ──
    fig, ax = plt.subplots(figsize=(9, 5.5))
    idx = np.arange(len(features))
    width = 0.38
    ax.bar(idx - width / 2, tree_imp, width, label="Decision Tree", color="#1f77b4")
    ax.bar(idx + width / 2, rf_imp, width, label="Random Forest", color="#ff7f0e")
    ax.set_xticks(idx)
    ax.set_xticklabels(features, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Impurity-based importance")
    ax.set_title("Lesson 6.6 — Feature importance: single tree vs Random Forest (Wine)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_feature_importance.png", dpi=140)
    plt.close(fig)

    # ── Plot 2: model comparison ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    names = [r["model"] for r in rows]
    short = [n.split(" (")[0].replace(" + Scale", "") for n in names]
    x = np.arange(len(names))
    axes[0].bar(x - 0.2, [r["train_acc"] for r in rows], 0.4, label="train", color="#1f77b4")
    axes[0].bar(x + 0.2, [r["test_acc"] for r in rows], 0.4, label="test", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=30, ha="right", fontsize=8)
    axes[0].set_ylim(0.5, 1.05)
    axes[0].set_title("Accuracy (Wine hold-out)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, [r["fit_ms"] for r in rows], color="#2ca02c")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("fit time (ms)")
    axes[1].set_title("Training time")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Lesson 6.6 — Model comparison on Wine (13 features)")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_model_comparison.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
