"""Precompute data for Lesson 6.2 — CART Training Algorithm.

Run:
    python generate_solutions.py

Outputs:
    lesson_6_2_solutions.json   — split candidates at root, gini-vs-entropy trees,
                                  hold-out metrics (browser renders, no .fit())
    outputs/lesson_6_2_metrics.csv
    outputs/01_root_split_candidates.png
    outputs/02_gini_vs_entropy.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

HERE = Path(__file__).resolve().parent
FEATURES = ["petal length (cm)", "petal width (cm)", "sepal length (cm)", "sepal width (cm)"]
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def weighted_gini(children_counts: list[np.ndarray]) -> tuple[float, list[float]]:
    """Weighted Gini of a split given class-count arrays of children."""
    total = sum(c.sum() for c in children_counts)
    ginis = []
    weighted = 0.0
    for c in children_counts:
        n = c.sum()
        if n == 0:
            ginis.append(0.0)
            continue
        p = c / n
        g = 1.0 - np.sum(p**2)
        ginis.append(float(g))
        weighted += (n / total) * g
    return weighted, ginis


def enumerate_root_splits(X: np.ndarray, y: np.ndarray, feature_idx: int) -> list[dict]:
    """Enumerate every threshold candidate on one feature at the root."""
    col = X[:, feature_idx]
    order = np.argsort(col)
    ys = y[order]
    xs = col[order]
    results = []
    # thresholds = midpoints between consecutive distinct values
    for i in range(len(xs) - 1):
        if xs[i] == xs[i + 1]:
            continue
        thr = float((xs[i] + xs[i + 1]) / 2.0)
        left_mask = col <= thr
        right_mask = ~left_mask
        left_counts = np.bincount(y[left_mask], minlength=3).astype(float)
        right_counts = np.bincount(y[right_mask], minlength=3).astype(float)
        wg, ginis = weighted_gini([left_counts, right_counts])
        n_left, n_right = int(left_counts.sum()), int(right_counts.sum())
        if n_left == 0 or n_right == 0:
            continue
        results.append(
            {
                "feature": FEATURES[feature_idx],
                "feature_idx": feature_idx,
                "threshold": round(thr, 3),
                "n_left": n_left,
                "n_right": n_right,
                "left_counts": [int(c) for c in left_counts],
                "right_counts": [int(c) for c in right_counts],
                "left_gini": round(ginis[0], 6),
                "right_gini": round(ginis[1], 6),
                "weighted_gini": round(wg, 6),
                "impurity_decrease": round(0.666667 - wg, 6),
            }
        )
    return results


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


def count_nodes(node: dict) -> tuple[int, int]:
    if node["leaf"]:
        return 1, 1
    l_nodes, l_leaves = count_nodes(node["left"])
    r_nodes, r_leaves = count_nodes(node["right"])
    return 1 + l_nodes + r_nodes, l_leaves + r_leaves


def main() -> None:
    iris = load_iris(as_frame=True)
    X = iris.data[FEATURES].to_numpy()
    y = iris.target.to_numpy()

    print("=== DATASET ===")
    print("Shape:", X.shape, "classes:", np.bincount(y).tolist())
    root_gini = 1.0 - 3 * (1 / 3) ** 2
    # entropy over 3 classes: -sum_k p_k*log2(p_k) = -3*(1/3)*log2(1/3) = 1.584963
    root_entropy = float(-3 * (1 / 3) * np.log2(1 / 3))
    print(f"Root gini = {root_gini:.6f}, root entropy = {root_entropy:.6f}")

    # ── 1. Root split candidates: all 4 features × all thresholds ──
    all_candidates = []
    for f in range(4):
        all_candidates.extend(enumerate_root_splits(X, y, f))
    all_candidates.sort(key=lambda c: c["weighted_gini"])
    best = all_candidates[0]
    print(f"\n=== ROOT SPLIT CANDIDATES ({len(all_candidates)} total) ===")
    print("Top 8 by weighted gini:")
    for c in all_candidates[:8]:
        print(
            f"  {c['feature']:<18} <= {c['threshold']:>5}  "
            f"wg={c['weighted_gini']:.4f}  Δ={c['impurity_decrease']:.4f}  "
            f"({c['n_left']}/{c['n_right']})"
        )
    print(
        f"\nBest: {best['feature']} <= {best['threshold']} "
        f"wg={best['weighted_gini']} (book: petal length <= 2.45)"
    )

    # ── 2. Gini vs Entropy on ALL 4 features ──
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    rows = []
    trees = {}
    for criterion in ["gini", "entropy"]:
        for depth in [2, 3, None]:
            m = DecisionTreeClassifier(
                criterion=criterion, max_depth=depth, random_state=42
            )
            m.fit(Xtr, ytr)
            tr = accuracy_score(ytr, m.predict(Xtr))
            te = accuracy_score(yte, m.predict(Xte))
            key = f"{criterion}_depth_{'none' if depth is None else depth}"
            nodes, leaves = count_nodes(tree_to_dict(m, FEATURES))
            trees[key] = {
                "criterion": criterion,
                "max_depth": depth,
                "train_acc": round(float(tr), 4),
                "test_acc": round(float(te), 4),
                "tree_depth": int(m.get_depth()),
                "n_leaves": int(m.get_n_leaves()),
                "n_nodes": nodes,
                "feature_importances": [round(float(v), 4) for v in m.feature_importances_],
                "tree": tree_to_dict(m, FEATURES),
                "export_text": export_text(m, feature_names=FEATURES, decimals=2),
            }
            rows.append(
                {
                    "config": f"{criterion}, depth={'None' if depth is None else depth}",
                    "criterion": criterion,
                    "max_depth": depth,
                    "train_acc": round(float(tr), 4),
                    "test_acc": round(float(te), 4),
                    "tree_depth": int(m.get_depth()),
                    "n_leaves": int(m.get_n_leaves()),
                    "n_nodes": nodes,
                }
            )
            print(f"{key:<28} train={tr:.3f} test={te:.3f} depth={m.get_depth()} leaves={m.get_n_leaves()}")

    # Where do gini and entropy DISAGREE? (depth=None full trees on 4 features)
    g_full = DecisionTreeClassifier(criterion="gini", random_state=42).fit(X, y)
    e_full = DecisionTreeClassifier(criterion="entropy", random_state=42).fit(X, y)
    same_structure = export_text(g_full, feature_names=FEATURES) == export_text(
        e_full, feature_names=FEATURES
    )
    print(f"\nFull trees identical structure (gini vs entropy)? {same_structure}")

    # ── 3. Entropy formula verification at a mixed node ──
    # node with counts [0, 50, 50]: entropy = -0.5*log2(0.5)*2 = 1.0
    p = np.array([0.0, 0.5, 0.5])
    ent_mixed = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    gini_mixed = float(1.0 - np.sum(p**2))
    print(f"Node [0,50,50]: entropy={ent_mixed:.6f} (expect 1.0), gini={gini_mixed:.6f} (expect 0.5)")

    payload = {
        "meta": {
            "features": FEATURES,
            "class_names": CLASS_NAMES,
            "n_samples": int(len(X)),
            "root_gini": round(float(root_gini), 6),
            "root_entropy": 1.584963,
            "n_root_candidates": len(all_candidates),
            "same_full_structure": bool(same_structure),
            "entropy_mixed_node": round(ent_mixed, 6),
            "gini_mixed_node": round(gini_mixed, 6),
        },
        "root_candidates": all_candidates[:30],  # top 30 for the interactive table
        "trees": trees,
        "holdout": rows,
        "points_4d": [
            [round(float(v), 3) for v in X[i]] + [int(y[i])] for i in range(len(X))
        ],
    }
    out = HERE / "lesson_6_2_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_6_2_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("config,train_acc,test_acc,tree_depth,n_leaves,n_nodes\n")
        for r in rows:
            f.write(
                f"{r['config']},{r['train_acc']},{r['test_acc']},"
                f"{r['tree_depth']},{r['n_leaves']},{r['n_nodes']}\n"
            )
    print(f"Saved: {csv}")

    # ── Plot 1: top root split candidates ──
    top = all_candidates[:10]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels = [f"{c['feature'].replace(' (cm)','')} ≤ {c['threshold']}" for c in top]
    colors = ["#2ca02c" if i == 0 else "#1f77b4" for i in range(len(top))]
    ax.barh(range(len(top)), [c["impurity_decrease"] for c in top], color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Impurity decrease (root gini 0.6667 − weighted gini)")
    ax.set_title("Lesson 6.2 — Top 10 root split candidates (all 4 Iris features)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_root_split_candidates.png", dpi=140)
    plt.close(fig)

    # ── Plot 2: gini vs entropy tree structures (depth 3) ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, crit in zip(axes, ["gini", "entropy"]):
        m = DecisionTreeClassifier(criterion=crit, max_depth=3, random_state=42).fit(X, y)
        from sklearn.tree import plot_tree

        plot_tree(
            m,
            feature_names=FEATURES,
            class_names=CLASS_NAMES,
            filled=True,
            rounded=True,
            ax=ax,
            proportion=True,
        )
        ax.set_title(f"criterion={crit} (depth=3, acc={m.score(X, y):.3f})")
    fig.suptitle("Lesson 6.2 — Gini vs Entropy on Iris 4-features")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_gini_vs_entropy.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
