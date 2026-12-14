"""Precompute data for Lesson 7.6 — Feature Importance (tree vs RF bias).

Run: python generate_solutions.py

Outputs:
    lesson_7_6_solutions.json
    outputs/lesson_7_6_metrics.csv
    outputs/01_importance_comparison.png
    outputs/02_high_cardinality_bias.png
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
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent


def main() -> None:
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("=== DATASET ===")
    print(f"X={X.shape}, n_features={len(feature_names)}")

    tree = DecisionTreeClassifier(random_state=42).fit(Xtr, ytr)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(Xtr, ytr)

    tree_imp = [round(float(v), 4) for v in tree.feature_importances_]
    rf_imp = [round(float(v), 4) for v in rf.feature_importances_]

    # Permutation importance on test set (more reliable)
    tree_perm = permutation_importance(tree, Xte, yte, n_repeats=10, random_state=42, n_jobs=-1)
    rf_perm = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=42, n_jobs=-1)
    tree_perm_mean = [round(float(v), 4) for v in tree_perm.importances_mean]
    rf_perm_mean = [round(float(v), 4) for v in rf_perm.importances_mean]

    print("\nTop 10 by RF impurity importance:")
    order = np.argsort(rf_imp)[::-1][:10]
    for i in order:
        print(f"  {feature_names[i]:<28} tree={tree_imp[i]:.3f} rf={rf_imp[i]:.3f} "
              f"rf_perm={rf_perm_mean[i]:.3f}")

    # High-cardinality bias demo: pure-noise continuous feature
    rng = np.random.RandomState(42)
    noise_feature = rng.randn(len(X), 1)
    X_aug = np.hstack([X, noise_feature])
    Xtr_aug, Xte_aug, _, _ = train_test_split(
        X_aug, y, test_size=0.25, random_state=42, stratify=y
    )
    tree_aug = DecisionTreeClassifier(random_state=42).fit(Xtr_aug, ytr)
    rf_aug = RandomForestClassifier(n_estimators=100, random_state=42).fit(Xtr_aug, ytr)
    noise_tree_imp = float(tree_aug.feature_importances_[-1])
    noise_rf_imp = float(rf_aug.feature_importances_[-1])
    print(f"\nHigh-cardinality bias demo (pure noise feature):")
    print(f"  tree importance of noise: {noise_tree_imp:.4f}")
    print(f"  RF importance of noise:   {noise_rf_imp:.4f}")

    payload = {
        "meta": {
            "dataset": "breast_cancer",
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "features": feature_names,
            "split": "75/25 stratify, random_state=42",
            "noise_feature_tree_imp": round(noise_tree_imp, 4),
            "noise_feature_rf_imp": round(noise_rf_imp, 4),
        },
        "importance": {
            "features": feature_names,
            "tree_impurity": tree_imp,
            "rf_impurity": rf_imp,
            "tree_permutation": tree_perm_mean,
            "rf_permutation": rf_perm_mean,
        },
        "bias_demo": {
            "noise_feature": "pure_noise_continuous",
            "tree_importance": round(noise_tree_imp, 4),
            "rf_importance": round(noise_rf_imp, 4),
        },
    }
    out = HERE / "lesson_7_6_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_6_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("feature,tree_impurity,rf_impurity,tree_perm,rf_perm\n")
        for i, name in enumerate(feature_names):
            f.write(f"{name},{tree_imp[i]},{rf_imp[i]},{tree_perm_mean[i]},{rf_perm_mean[i]}\n")
    print(f"Saved: {csv}")

    # Plot 1: top 15 features, tree vs RF impurity
    fig, ax = plt.subplots(figsize=(10, 6))
    top_idx = np.argsort(rf_imp)[::-1][:15]
    names = [feature_names[i] for i in top_idx]
    x = np.arange(len(names))
    width = 0.38
    ax.barh(x - width / 2, [rf_imp[i] for i in top_idx], width, label="Random Forest", color="#1f77b4")
    ax.barh(x + width / 2, [tree_imp[i] for i in top_idx], width, label="Single tree", color="#ff7f0e")
    ax.set_yticks(x)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Impurity-based importance")
    ax.set_title("Lesson 7.6 — Tree vs RF feature importance (top 15)")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_importance_comparison.png", dpi=140)
    plt.close(fig)

    # Plot 2: high-cardinality bias demo
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.bar(["Single tree", "Random Forest"], [noise_tree_imp, noise_rf_imp],
           color=["#ff7f0e", "#1f77b4"])
    ax.set_ylabel("Importance of pure-noise feature")
    ax.set_title("Lesson 7.6 — High-cardinality bias: tree favors noise feature more")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_high_cardinality_bias.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
