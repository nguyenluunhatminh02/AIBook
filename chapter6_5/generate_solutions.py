"""Precompute data for Lesson 6.5 — Sensitivity & Limitations.

Run:
    python generate_solutions.py

Outputs:
    lesson_6_5_solutions.json   — rotation angle grid + bootstrap instability
                                  samples for browser demo
    outputs/lesson_6_5_metrics.csv
    outputs/01_rotation_sensitivity.png
    outputs/02_instability_bootstrap.png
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
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
FEATURES = ["petal length (cm)", "petal width (cm)"]
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def rotate(X: np.ndarray, angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return X @ R.T


def main() -> None:
    iris = load_iris(as_frame=True)
    X = iris.data[FEATURES].to_numpy()
    y = iris.target.to_numpy()

    print("=== ROTATION SENSITIVITY ===")
    print(f"Features: {FEATURES}, n={len(X)}")

    # ── Rotation grid ──
    angles = list(range(0, 91, 10))
    rot_rows = []
    rot_points = {}
    for ang in angles:
        Xr = rotate(X, ang)
        m = DecisionTreeClassifier(max_depth=None, random_state=42).fit(Xr, y)
        acc = float(m.score(Xr, y))
        rot_rows.append(
            {
                "angle": ang,
                "train_acc": round(acc, 4),
                "tree_depth": int(m.get_depth()),
                "n_leaves": int(m.get_n_leaves()),
            }
        )
        # store rotated points at key angles for browser scatter
        if ang in (0, 30, 45, 60, 90):
            rot_points[str(ang)] = [
                [round(float(Xr[i, 0]), 4), round(float(Xr[i, 1]), 4), int(y[i])]
                for i in range(len(X))
            ]
        print(f"  angle={ang:>3}°  train_acc={acc:.3f}  depth={m.get_depth()}  leaves={m.get_n_leaves()}")

    # ── Compare: same rotation applied to a linear model (SVM-like boundary via LDA-ish) ──
    # Use a simple approach: accuracy of a linear classifier should be rotation-invariant-ish
    # Actually LogisticRegression is rotation equivariant; tree is not.
    from sklearn.linear_model import LogisticRegression

    lin_rows = []
    for ang in angles:
        Xr = rotate(X, ang)
        clf = LogisticRegression(max_iter=500).fit(Xr, y)
        acc = float(clf.score(Xr, y))
        lin_rows.append({"angle": ang, "train_acc": round(acc, 4)})
    print("\nLogisticRegression (rotation should barely matter):")
    for r in lin_rows[::3]:
        print(f"  angle={r['angle']:>3}°  acc={r['train_acc']:.3f}")

    # ── Bootstrap instability: refit on 80% samples, 10 runs ──
    rng = np.random.RandomState(42)
    runs = []
    split_records = []  # first-split feature+threshold per run
    for run in range(10):
        idx = rng.choice(len(X), size=int(0.8 * len(X)), replace=False)
        Xb, yb = X[idx], y[idx]
        m = DecisionTreeClassifier(max_depth=None, random_state=run).fit(Xb, yb)
        acc = float(m.score(X, y))
        runs.append(
            {
                "run": run,
                "train_acc_full": round(acc, 4),
                "tree_depth": int(m.get_depth()),
                "n_leaves": int(m.get_n_leaves()),
                "first_feature": FEATURES[m.tree_.feature[0]],
                "first_threshold": round(float(m.tree_.threshold[0]), 3),
            }
        )
        split_records.append(
            (FEATURES[m.tree_.feature[0]], round(float(m.tree_.threshold[0]), 3))
        )
        print(
            f"  run={run} full_acc={acc:.3f} depth={m.get_depth()} "
            f"first_split={FEATURES[m.tree_.feature[0]]} <= {m.tree_.threshold[0]:.3f}"
        )

    unique_splits = sorted(set(split_records))
    print(f"\nUnique first splits across 10 bootstraps: {len(unique_splits)} -> {unique_splits}")

    accs = [r["train_acc_full"] for r in runs]
    print(
        f"Full-data acc: mean={np.mean(accs):.4f} std={np.std(accs):.4f} "
        f"min={min(accs)} max={max(accs)}"
    )

    payload = {
        "meta": {
            "features": FEATURES,
            "class_names": CLASS_NAMES,
            "n_samples": int(len(X)),
            "angles": angles,
            "n_bootstrap_runs": 10,
            "bootstrap_sample_frac": 0.8,
            "unique_first_splits": len(unique_splits),
            "acc_mean": round(float(np.mean(accs)), 4),
            "acc_std": round(float(np.std(accs)), 4),
        },
        "rotation": rot_rows,
        "rotation_points": rot_points,
        "logistic": lin_rows,
        "bootstrap": runs,
        "points": [
            [round(float(X[i, 0]), 4), round(float(X[i, 1]), 4), int(y[i])]
            for i in range(len(X))
        ],
    }
    out = HERE / "lesson_6_5_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_6_5_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("kind,index,train_acc,tree_depth,n_leaves,first_feature,first_threshold\n")
        for r in rot_rows:
            f.write(f"rotation,{r['angle']},{r['train_acc']},{r['tree_depth']},{r['n_leaves']},,\n")
        for r in runs:
            f.write(
                f"bootstrap,{r['run']},{r['train_acc_full']},{r['tree_depth']},"
                f"{r['n_leaves']},{r['first_feature']},{r['first_threshold']}\n"
            )
    print(f"Saved: {csv}")

    # ── Plot 1: accuracy vs angle (tree vs logistic) ──
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        [r["angle"] for r in rot_rows],
        [r["train_acc"] for r in rot_rows],
        "o-",
        label="Decision Tree (unpruned)",
        color="#1f77b4",
        linewidth=2,
    )
    ax.plot(
        [r["angle"] for r in lin_rows],
        [r["train_acc"] for r in lin_rows],
        "s--",
        label="Logistic Regression",
        color="#ff7f0e",
        linewidth=2,
    )
    ax.set_xlabel("Rotation angle (degrees)")
    ax.set_ylabel("Train accuracy")
    ax.set_title("Lesson 6.5 — Trees are sensitive to feature rotation")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim(0.5, 1.05)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_rotation_sensitivity.png", dpi=140)
    plt.close(fig)

    # ── Plot 2: bootstrap first-split distribution + accuracy ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    labels = [f"run {r['run']}\n{r['first_feature'].split()[0]}≤{r['first_threshold']}" for r in runs]
    colors = ["#1f77b4" if "petal length" in r["first_feature"] else "#ff7f0e" for r in runs]
    ax.bar(range(len(runs)), [r["train_acc_full"] for r in runs], color=colors)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Accuracy on full data")
    ax.set_title("First split varies across bootstrap samples")
    ax.set_ylim(0.85, 1.02)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    ax.bar(range(len(runs)), [r["n_leaves"] for r in runs], color="#2ca02c")
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([f"run {r['run']}" for r in runs], fontsize=8)
    ax.set_ylabel("Number of leaves")
    ax.set_title("Tree size varies too")
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Lesson 6.5 — Bootstrap instability: small data change → different tree")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_instability_bootstrap.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
