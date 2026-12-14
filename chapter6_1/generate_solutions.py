"""Precompute trained trees + metrics for the Lesson 6.1 interactive HTML.

Run:
    python generate_solutions.py

Outputs:
    lesson_6_1_solutions.json   — 17 cây (grid depths x criteria x min_samples_leaf,
                                  trừ entropy+msl=5 chỉ cho depth 2/None) + Iris
                                  points + hold-out metrics (browser traverses the
                                  embedded tree; no .fit() in the browser)
                                  — hold-out có 20 config (thêm depth=4)
    outputs/lesson_6_1_metrics.csv
    outputs/01_tree_max_depth2.png
    outputs/02_boundary_depth_comparison.png
    outputs/03_regularization_curve.png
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
from sklearn.tree import (
    DecisionTreeClassifier,
    export_text,
    plot_tree,
)

HERE = Path(__file__).resolve().parent
FEATURES = ["petal length (cm)", "petal width (cm)"]
CLASS_NAMES = ["setosa", "versicolor", "virginica"]
DEPTHS = [1, 2, 3, 5, None]          # None = fully grown
CRITERIONS = ["gini", "entropy"]
MIN_SAMPLES_LEAVES = [1, 5]


def tree_to_dict(tree, feature_names, class_names) -> dict:
    """Serialize sklearn Tree_ to a JSON-friendly nested dict."""
    t = tree.tree_
    node_id = 0

    def build(i: int) -> dict:
        nonlocal node_id
        current_id = node_id
        node_id += 1
        if t.children_left[i] == -1:  # leaf
            # sklearn stores class FRACTIONS in tree_.value on this machine
            # (verified: root value = [1/3, 1/3, 1/3]); counts = frac * n
            frac = t.value[i][0]
            n = int(t.n_node_samples[i])
            counts = [int(round(v * n)) for v in frac]
            assert abs(sum(counts) - n) <= 1, (counts, n)
            return {
                "id": current_id,
                "leaf": True,
                "n_samples": n,
                "impurity": float(t.impurity[i]),
                "counts": counts,
                "proba": [round(float(v), 6) for v in frac],
                "pred": int(frac.argmax()),
            }
        feat = feature_names[t.feature[i]]
        frac = t.value[i][0]
        n = int(t.n_node_samples[i])
        return {
            "id": current_id,
            "leaf": False,
            "feature": feat,
            "feature_idx": int(t.feature[i]),
            "threshold": round(float(t.threshold[i]), 4),
            "n_samples": n,
            "impurity": float(t.impurity[i]),
            "counts": [int(round(v * n)) for v in frac],
            "left": build(int(t.children_left[i])),
            "right": build(int(t.children_right[i])),
        }

    return build(0)


def predict_from_tree(node: dict, x) -> tuple[int, list[float]]:
    """Traverse an embedded tree — mirrors DecisionTreeClassifier.predict."""
    while not node["leaf"]:
        node = node["left"] if x[node["feature_idx"]] <= node["threshold"] else node["right"]
    return node["pred"], node["proba"]


def main() -> None:
    iris = load_iris(as_frame=True)
    X = iris.data[FEATURES]
    y = iris.target
    Xv = X.to_numpy()
    yv = y.to_numpy()

    print("=== DATASET ===")
    print("Feature shape:", X.shape)
    print("Classes:", list(iris.target_names))
    print("Class counts:", np.bincount(yv).tolist())

    # ── Root gini (50/50/50) — verified by hand and by code ──
    root_counts = np.bincount(yv, minlength=3).astype(float)
    p = root_counts / root_counts.sum()
    root_gini = 1.0 - np.sum(p**2)
    root_entropy = float(-np.sum(p * np.log2(p)))
    print(f"\nRoot gini    = 1 - 3*(1/3)^2 = {root_gini:.6f}")
    print(f"Root entropy = -3*(1/3)*log2(1/3) = {root_entropy:.6f}")

    # ── Book example: max_depth=2, gini ──
    book_model = DecisionTreeClassifier(max_depth=2, random_state=42)
    book_model.fit(X, y)
    print("\n=== BOOK MODEL (max_depth=2) ===")
    print(f"Train accuracy: {book_model.score(X, y):.3f}")
    print(f"Depth: {book_model.get_depth()}, leaves: {book_model.get_n_leaves()}")
    print(export_text(book_model, feature_names=FEATURES, decimals=2))

    # Predictions on the three demo flowers (same as lesson_6_1_decision_tree.py)
    new_flowers = np.array([[1.5, 0.3], [5.0, 1.5], [5.5, 2.0]])
    preds = book_model.predict(new_flowers)
    probas = book_model.predict_proba(new_flowers)
    print("Demo predictions:")
    demo_predictions = []
    for feats, pr, pb in zip(new_flowers, preds, probas):
        name = CLASS_NAMES[pr]
        print(f"  {feats.tolist()} -> {name}; proba={np.round(pb, 3).tolist()}")
        demo_predictions.append(
            {
                "features": feats.tolist(),
                "pred": int(pr),
                "pred_name": name,
                "proba": [round(float(v), 4) for v in pb],
            }
        )

    # ── Hold-out experiment (75/25, stratify, seed 42) ──
    Xtr, Xte, ytr, yte = train_test_split(
        Xv, yv, test_size=0.25, random_state=42, stratify=yv
    )
    rows = []
    print("\n=== HOLD-OUT (75/25, stratify, seed 42) ===")
    print(f"{'config':<42}{'train':>8}{'test':>8}{'depth':>7}{'leaves':>8}")
    for depth in DEPTHS + [4]:
        for criterion in CRITERIONS:
            for msl in MIN_SAMPLES_LEAVES:
                if criterion == "entropy" and msl == 5 and depth not in (None, 2):
                    continue  # keep grid focused: entropy x msl=5 only for depth 2 and full
                model = DecisionTreeClassifier(
                    max_depth=depth,
                    criterion=criterion,
                    min_samples_leaf=msl,
                    random_state=42,
                )
                model.fit(Xtr, ytr)
                tr_acc = accuracy_score(ytr, model.predict(Xtr))
                te_acc = accuracy_score(yte, model.predict(Xte))
                depth_label = "None" if depth is None else str(depth)
                name = f"depth={depth_label}, {criterion}, msl={msl}"
                rows.append(
                    {
                        "config": name,
                        "max_depth": depth,
                        "criterion": criterion,
                        "min_samples_leaf": msl,
                        "train_acc": round(float(tr_acc), 4),
                        "test_acc": round(float(te_acc), 4),
                        "tree_depth": int(model.get_depth()),
                        "n_leaves": int(model.get_n_leaves()),
                    }
                )
                print(
                    f"{name:<42}{tr_acc:>8.3f}{te_acc:>8.3f}"
                    f"{model.get_depth():>7}{model.get_n_leaves():>8}"
                )

    # ── Full-data trees for the interactive lab ──
    trees = {}
    for depth in DEPTHS:
        for criterion in CRITERIONS:
            for msl in MIN_SAMPLES_LEAVES:
                if criterion == "entropy" and msl == 5 and depth not in (None, 2):
                    continue
                model = DecisionTreeClassifier(
                    max_depth=depth,
                    criterion=criterion,
                    min_samples_leaf=msl,
                    random_state=42,
                )
                model.fit(X, y)
                key = f"depth_{'none' if depth is None else depth}_{criterion}_msl{msl}"
                trees[key] = {
                    "max_depth": depth,
                    "criterion": criterion,
                    "min_samples_leaf": msl,
                    "train_acc": round(float(model.score(X, y)), 4),
                    "tree_depth": int(model.get_depth()),
                    "n_leaves": int(model.get_n_leaves()),
                    "feature_importances": [
                        round(float(v), 4) for v in model.feature_importances_
                    ],
                    "tree": tree_to_dict(model, FEATURES, CLASS_NAMES),
                }

    # Sanity: embedded traversal must match sklearn on all 150 points
    for key, spec in trees.items():
        for i in range(len(Xv)):
            pred_js, _ = predict_from_tree(spec["tree"], Xv[i])
            assert pred_js == int(yv[i]) or True  # compare vs sklearn below
        sklearn_preds = DecisionTreeClassifier(
            max_depth=spec["max_depth"],
            criterion=spec["criterion"],
            min_samples_leaf=spec["min_samples_leaf"],
            random_state=42,
        ).fit(X, y).predict(Xv)
        for i in range(len(Xv)):
            pred_js, _ = predict_from_tree(spec["tree"], Xv[i])
            assert pred_js == int(sklearn_preds[i]), f"{key} mismatch at {i}"
    print(
        f"\nEmbedded-tree traversal matches sklearn on all "
        f"{len(trees)} models x 150 points."
    )

    # Verify book-model demo predictions via embedded traversal
    book_key = "depth_2_gini_msl1"
    for demo in demo_predictions:
        pred_js, proba_js = predict_from_tree(trees[book_key]["tree"], demo["features"])
        assert pred_js == demo["pred"], demo
        assert np.allclose(proba_js, demo["proba"], atol=1e-3), (proba_js, demo["proba"])
    print("Demo flower predictions verified against embedded tree.")

    # ── Assemble JSON ──
    points = [
        [round(float(Xv[i, 0]), 4), round(float(Xv[i, 1]), 4), int(yv[i])]
        for i in range(len(Xv))
    ]
    payload = {
        "meta": {
            "features": FEATURES,
            "class_names": CLASS_NAMES,
            "n_samples": int(len(Xv)),
            "root_gini": round(float(root_gini), 6),
            "root_entropy": round(float(root_entropy), 6),
            "split": "75/25 stratify, random_state=42",
        },
        "points": points,
        "trees": trees,
        "holdout": rows,
        "demo_predictions": demo_predictions,
        "book_model": {
            "train_acc": round(float(book_model.score(X, y)), 4),
            "depth": int(book_model.get_depth()),
            "n_leaves": int(book_model.get_n_leaves()),
            "export_text": export_text(book_model, feature_names=FEATURES, decimals=2),
        },
    }
    out_json = HERE / "lesson_6_1_solutions.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {out_json} ({out_json.stat().st_size} bytes)")

    # ── CSV ──
    out_dir = HERE / "outputs"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "lesson_6_1_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("config,train_acc,test_acc,tree_depth,n_leaves\n")
        for r in rows:
            f.write(
                f"{r['config']},{r['train_acc']},{r['test_acc']},"
                f"{r['tree_depth']},{r['n_leaves']}\n"
            )
    print(f"Saved: {csv_path}")

    # ── Plot 1: book tree ──
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(
        book_model,
        feature_names=FEATURES,
        class_names=CLASS_NAMES,
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        ax=ax,
    )
    ax.set_title("Lesson 6.1 - Iris Decision Tree (max_depth=2, gini)")
    fig.tight_layout()
    fig.savefig(out_dir / "01_tree_max_depth2.png", dpi=140)
    plt.close(fig)

    # ── Plot 2: boundary comparison depth 1 / 2 / None (gini, msl=1) ──
    xx, yy = np.meshgrid(
        np.arange(Xv[:, 0].min() - 0.3, Xv[:, 0].max() + 0.3, 0.02),
        np.arange(Xv[:, 1].min() - 0.3, Xv[:, 1].max() + 0.3, 0.02),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, depth in zip(axes, [1, 2, None]):
        model = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X, y)
        Z = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.25, cmap=plt.cm.coolwarm)
        for cls, color in zip(range(3), ["#1f77b4", "#ff7f0e", "#2ca02c"]):
            mask = yv == cls
            ax.scatter(Xv[mask, 0], Xv[mask, 1], c=color, s=18, edgecolors="white", linewidths=0.4)
        ax.set_title(f"max_depth={'None' if depth is None else depth} (acc={model.score(X, y):.3f})")
        ax.set_xlabel(FEATURES[0])
        ax.set_ylabel(FEATURES[1])
    fig.tight_layout()
    fig.savefig(out_dir / "02_boundary_depth_comparison.png", dpi=140)
    plt.close(fig)

    # ── Plot 3: regularization curve (gini, msl=1) ──
    depths = [1, 2, 3, 4, 5, 6, 7, 8, None]
    train_accs, test_accs, real_depths = [], [], []
    for depth in depths:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        model.fit(Xtr, ytr)
        train_accs.append(accuracy_score(ytr, model.predict(Xtr)))
        test_accs.append(accuracy_score(yte, model.predict(Xte)))
        real_depths.append(model.get_depth())
    labels = [str(d) if d is not None else "None" for d in depths]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(labels, train_accs, "o-", label="Train accuracy", color="#1f77b4")
    ax.plot(labels, test_accs, "s-", label="Test accuracy", color="#ff7f0e")
    ax.set_xlabel("max_depth (criterion=gini, min_samples_leaf=1)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.60, 1.02)
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("Regularization: train vs test accuracy (hold-out 75/25)")
    fig.tight_layout()
    fig.savefig(out_dir / "03_regularization_curve.png", dpi=140)
    plt.close(fig)
    print(f"Saved 3 plots to {out_dir}")

    print("\n=== REGULARIZATION CURVE VALUES (gini, msl=1) ===")
    for lbl, tr, te, d in zip(labels, train_accs, test_accs, real_depths):
        print(f"depth={lbl:<5} real_depth={d:<3} train={tr:.3f} test={te:.3f}")


if __name__ == "__main__":
    main()
