"""Precompute data for Lesson 6.4 — Decision Tree Regression.

Run:
    python generate_solutions.py

Outputs:
    lesson_6_4_solutions.json   — regression trees on quadratic + sine data,
                                  hold-out metrics, embedded trees for browser
    outputs/lesson_6_4_metrics.csv
    outputs/01_regression_steps.png
    outputs/02_depth_comparison.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent


def tree_to_dict(tree, feature_names) -> dict:
    t = tree.tree_

    def build(i: int) -> dict:
        if t.children_left[i] == -1:
            # regressor: t.value[i] has shape (n_outputs, 1) → leaf value is mean
            return {
                "leaf": True,
                "n_samples": int(t.n_node_samples[i]),
                "impurity": float(t.impurity[i]),  # MSE at leaf for regressor
                "value": round(float(np.asarray(t.value[i]).ravel()[0]), 6),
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


def make_quadratic(n: int = 100, seed: int = 42):
    """Book-style quadratic: y = x² + noise, x ~ U[-1, 1] (approximate)."""
    rng = np.random.RandomState(seed)
    X = rng.rand(n, 1) * 2 - 1  # [-1, 1]
    y = X[:, 0] ** 2 + rng.randn(n) * 0.15
    return X, y


def make_sine(n: int = 120, seed: int = 42):
    rng = np.random.RandomState(seed)
    X = rng.rand(n, 1) * 4 - 2  # [-2, 2]
    y = np.sin(X[:, 0] * 2.5) + rng.randn(n) * 0.2
    return X, y


def main() -> None:
    trees = {}
    rows = []
    datasets = {}

    for name, maker in [("quadratic", make_quadratic), ("sine", make_sine)]:
        X, y = maker()
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
        datasets[name] = {
            "points": [
                [round(float(X[i, 0]), 4), round(float(y[i]), 4)] for i in range(len(X))
            ]
        }
        print(f"=== {name.upper()} === n={len(X)}, y range [{y.min():.2f}, {y.max():.2f}]")

        for depth in [1, 2, 3, 5, None]:
            m = DecisionTreeRegressor(max_depth=depth, random_state=42)
            m.fit(Xtr, ytr)
            ptr = m.predict(Xtr)
            pte = m.predict(Xte)
            tr_mse = float(mean_squared_error(ytr, ptr))
            te_mse = float(mean_squared_error(yte, pte))
            te_mae = float(mean_absolute_error(yte, pte))
            te_r2 = float(r2_score(yte, pte))
            key = f"{name}_depth_{'none' if depth is None else depth}"
            m_full = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(X, y)
            trees[key] = {
                "dataset": name,
                "max_depth": depth,
                "train_mse": round(tr_mse, 6),
                "test_mse": round(te_mse, 6),
                "test_mae": round(te_mae, 6),
                "test_r2": round(te_r2, 4),
                "tree_depth": int(m.get_depth()),
                "n_leaves": int(m.get_n_leaves()),
                "tree": tree_to_dict(m_full, ["x"]),
            }
            rows.append(
                {
                    "config": key,
                    "dataset": name,
                    "max_depth": depth,
                    "train_mse": round(tr_mse, 6),
                    "test_mse": round(te_mse, 6),
                    "test_mae": round(te_mae, 6),
                    "test_r2": round(te_r2, 4),
                    "tree_depth": int(m.get_depth()),
                    "n_leaves": int(m.get_n_leaves()),
                }
            )
            print(
                f"  depth={str(depth):<5} train_mse={tr_mse:.4f} "
                f"test_mse={te_mse:.4f} r2={te_r2:.3f} leaves={m.get_n_leaves()}"
            )

    # Linear baseline on quadratic (for comparison in lesson)
    from sklearn.linear_model import LinearRegression

    Xq, yq = make_quadratic()
    Xtr, Xte, ytr, yte = train_test_split(Xq, yq, test_size=0.25, random_state=42)
    lin = LinearRegression().fit(Xtr, ytr)
    lin_mse = float(mean_squared_error(yte, lin.predict(Xte)))
    print(f"\nLinearRegression on quadratic: test_mse={lin_mse:.4f} "
          f"(tree depth=2 test_mse={trees['quadratic_depth_2']['test_mse']:.4f})")

    payload = {
        "meta": {
            "datasets": list(datasets.keys()),
            "split": "75/25, random_state=42",
            "linear_baseline_quadratic_mse": round(lin_mse, 6),
            "quadratic_noise": 0.15,
            "sine_noise": 0.2,
        },
        "datasets": datasets,
        "trees": trees,
        "holdout": rows,
    }
    out = HERE / "lesson_6_4_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_6_4_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("config,dataset,max_depth,train_mse,test_mse,test_mae,test_r2,tree_depth,n_leaves\n")
        for r in rows:
            f.write(
                f"{r['config']},{r['dataset']},{r['max_depth']},{r['train_mse']},"
                f"{r['test_mse']},{r['test_mae']},{r['test_r2']},"
                f"{r['tree_depth']},{r['n_leaves']}\n"
            )
    print(f"Saved: {csv}")

    # ── Plot 1: step function fit on quadratic ──
    X, y = make_quadratic(200)
    Xs = np.sort(X, axis=0)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, depth in zip(axes, [1, 3, None]):
        m = DecisionTreeRegressor(max_depth=depth, random_state=42).fit(X, y)
        pred = m.predict(Xs)
        ax.scatter(X, y, s=14, alpha=0.5, color="#1f77b4", label="data")
        ax.plot(Xs, pred, color="#ff7f0e", linewidth=2.2, label="tree prediction")
        ax.set_title(f"max_depth={'None' if depth is None else depth} "
                     f"(leaves={m.get_n_leaves()})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Lesson 6.4 — Regression trees approximate with horizontal steps")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_regression_steps.png", dpi=140)
    plt.close(fig)

    # ── Plot 2: MSE vs depth for both datasets ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, ds in zip(axes, ["quadratic", "sine"]):
        sub = [r for r in rows if r["dataset"] == ds]
        labels = [str(r["max_depth"]) for r in sub]
        ax.plot(labels, [r["train_mse"] for r in sub], "o-", label="train MSE", color="#1f77b4")
        ax.plot(labels, [r["test_mse"] for r in sub], "s-", label="test MSE", color="#ff7f0e")
        ax.set_title(ds)
        ax.set_xlabel("max_depth")
        ax.set_ylabel("MSE")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle("Lesson 6.4 — Train/test MSE vs max_depth (regression)")
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_depth_comparison.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
