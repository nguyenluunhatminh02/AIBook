"""Precompute data for Lesson 6.3 — Regularization.

Run:
    python generate_solutions.py

Outputs:
    lesson_6_3_solutions.json   — grid of regularization configs (depth / msl /
                                  min_samples_split / max_leaf_nodes / ccp) with
                                  embedded trees for browser rendering
    outputs/lesson_6_3_metrics.csv
    outputs/01_overfitting_noisy.png
    outputs/02_regularization_grid.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_classification, load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
CLASS_NAMES = ["class 0", "class 1"]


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


def count_leaves(node: dict) -> int:
    return 1 if node["leaf"] else count_leaves(node["left"]) + count_leaves(node["right"])


def main() -> None:
    # ── Noisy moons-like dataset for overfitting demo ──
    X, y = make_classification(
        n_samples=500,
        n_features=2,
        n_redundant=0,
        n_informative=2,
        n_clusters_per_class=1,
        flip_y=0.08,
        class_sep=0.8,
        random_state=42,
    )
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    print("=== NOISY DATASET ===")
    print(f"X={X.shape}, class counts={np.bincount(y).tolist()}")

    # ── Regularization grid on noisy data ──
    configs = []

    # A: max_depth
    for d in [1, 2, 3, 5, 8, None]:
        configs.append(("max_depth", d, {"max_depth": d}))
    # B: min_samples_leaf
    for m in [1, 5, 15, 40]:
        configs.append(("min_samples_leaf", m, {"min_samples_leaf": m}))
    # C: min_samples_split
    for s in [2, 10, 30, 60]:
        configs.append(("min_samples_split", s, {"min_samples_split": s}))
    # D: max_leaf_nodes
    for ml in [2, 4, 8, 16, None]:
        configs.append(("max_leaf_nodes", ml, {"max_leaf_nodes": ml}))
    # E: ccp_alpha (cost-complexity pruning)
    # find effective alphas first
    tmp = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr)
    path = tmp.cost_complexity_pruning_path(Xtr, ytr)
    alphas = path["ccp_alphas"]
    unique_alphas = sorted(set(float(a) for a in alphas))
    picked = [unique_alphas[0]]
    for a in unique_alphas[1:]:
        if a > picked[-1] * 1.5 or len(picked) < 4:
            if len(picked) < 5:
                picked.append(a)
    for a in picked[:5]:
        configs.append(("ccp_alpha", round(a, 6), {"ccp_alpha": a}))

    rows = []
    trees = {}
    print("\n=== REGULARIZATION GRID (hold-out 75/25) ===")
    print(f"{'param':<20}{'value':<10}{'train':>8}{'test':>8}{'depth':>7}{'leaves':>8}")
    for param, value, kwargs in configs:
        m = DecisionTreeClassifier(random_state=42, **kwargs)
        m.fit(Xtr, ytr)
        tr = accuracy_score(ytr, m.predict(Xtr))
        te = accuracy_score(yte, m.predict(Xte))
        key = f"{param}_{value}"
        # fit on ALL data for the interactive demo (browser renders regions)
        m_full = DecisionTreeClassifier(random_state=42, **kwargs).fit(X, y)
        td = tree_to_dict(m_full, ["feature 0", "feature 1"])
        trees[key] = {
            "param": param,
            "value": value,
            "train_acc": round(float(tr), 4),
            "test_acc": round(float(te), 4),
            # depth/leaves of the FULL-data tree embedded below (matches canvas)
            "tree_depth": int(m_full.get_depth()),
            "n_leaves": int(m_full.get_n_leaves()),
            "tree": td,
        }
        rows.append(
            {
                "config": key,
                "param": param,
                "value": value,
                "train_acc": round(float(tr), 4),
                "test_acc": round(float(te), 4),
                "tree_depth": int(m.get_depth()),
                "n_leaves": int(m.get_n_leaves()),
            }
        )
        print(
            f"{param:<20}{str(value):<10}{tr:>8.3f}{te:>8.3f}"
            f"{m.get_depth():>7}{m.get_n_leaves():>8}"
        )

    # ── Key insight numbers ──
    unpruned = trees["max_depth_None"]
    depth3 = trees["max_depth_3"]
    msl40 = trees["min_samples_leaf_40"]
    # Note: trees dict uses full-data tree (m_full), while holdout rows use train-fitted tree (m)
    # README/notebook report 50 leaves from train tree; full-data tree has 68 leaves
    unpruned_train = [r for r in rows if r["config"]=="max_depth_None"][0]
    print(
        f"\nKey: unpruned train={unpruned['train_acc']} test={unpruned['test_acc']} "
        f"leaves={unpruned_train['n_leaves']} (train tree) / {unpruned['n_leaves']} (full-data tree)"
    )
    print(
        f"     depth=3 train={depth3['train_acc']} test={depth3['test_acc']}"
    )
    msl40_train = [r for r in rows if r["config"]=="min_samples_leaf_40"][0]
    print(
        f"     msl=40 train={msl40['train_acc']} test={msl40['test_acc']} "
        f"leaves={msl40_train['n_leaves']} (train tree) / {msl40['n_leaves']} (full-data tree)"
    )

    # points for browser scatter
    points = [
        [round(float(X[i, 0]), 4), round(float(X[i, 1]), 4), int(y[i])]
        for i in range(len(X))
    ]

    payload = {
        "meta": {
            "features": ["feature 0", "feature 1"],
            "class_names": CLASS_NAMES,
            "n_samples": int(len(X)),
            "n_features": 2,
            "flip_y": 0.08,
            "class_sep": 0.8,
            "split": "75/25 stratify, random_state=42",
            "ccp_alphas_picked": picked[:5],
            "best_test_acc": max(r["test_acc"] for r in rows),
        },
        "points": points,
        "trees": trees,
        "holdout": rows,
    }
    out = HERE / "lesson_6_3_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_6_3_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("config,param,value,train_acc,test_acc,tree_depth,n_leaves\n")
        for r in rows:
            f.write(
                f"{r['config']},{r['param']},{r['value']},{r['train_acc']},"
                f"{r['test_acc']},{r['tree_depth']},{r['n_leaves']}\n"
            )
    print(f"Saved: {csv}")

    # ── Plot 1: unpruned vs depth=3 boundary ──
    xx, yy = np.meshgrid(
        np.arange(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 0.02),
        np.arange(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 0.02),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (label, kw) in zip(
        axes,
        [
            ("max_depth=None (overfit)", {"max_depth": None}),
            ("max_depth=3", {"max_depth": 3}),
            ("min_samples_leaf=40", {"min_samples_leaf": 40}),
        ],
    ):
        m = DecisionTreeClassifier(random_state=42, **kw).fit(Xtr, ytr)
        Z = m.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.25, cmap=plt.cm.coolwarm)
        for cls, color in zip(range(2), ["#1f77b4", "#ff7f0e"]):
            mask = y == cls
            ax.scatter(
                X[mask, 0], X[mask, 1], c=color, s=14, edgecolors="white", linewidths=0.3
            )
        te = accuracy_score(yte, m.predict(Xte))
        ax.set_title(f"{label} (test={te:.3f})")
        ax.set_xlabel("feature 0")
        ax.set_ylabel("feature 1")
    fig.suptitle("Lesson 6.3 — Regularization tames the decision boundary")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_overfitting_noisy.png", dpi=140)
    plt.close(fig)

    # ── Plot 2: train/test vs max_depth + msl ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    depth_rows = [r for r in rows if r["param"] == "max_depth"]
    labels = [str(r["value"]) for r in depth_rows]
    axes[0].plot(labels, [r["train_acc"] for r in depth_rows], "o-", label="train", color="#1f77b4")
    axes[0].plot(labels, [r["test_acc"] for r in depth_rows], "s-", label="test", color="#ff7f0e")
    axes[0].set_title("max_depth")
    axes[0].set_xlabel("max_depth")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    msl_rows = [r for r in rows if r["param"] == "min_samples_leaf"]
    labels2 = [str(r["value"]) for r in msl_rows]
    axes[1].plot(labels2, [r["train_acc"] for r in msl_rows], "o-", label="train", color="#1f77b4")
    axes[1].plot(labels2, [r["test_acc"] for r in msl_rows], "s-", label="test", color="#ff7f0e")
    axes[1].set_title("min_samples_leaf")
    axes[1].set_xlabel("min_samples_leaf")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle("Lesson 6.3 — Train vs test accuracy under regularization (hold-out)")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_regularization_grid.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
