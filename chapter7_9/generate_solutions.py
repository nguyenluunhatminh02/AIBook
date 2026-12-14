"""Precompute data for Lesson 7.9 — Gradient Boosting Tuning.

Run: python generate_solutions.py

Outputs:
    lesson_7_9_solutions.json
    outputs/lesson_7_9_metrics.csv
    outputs/01_grid_search.png
    outputs/02_early_stopping.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split, GridSearchCV

HERE = Path(__file__).resolve().parent


def main() -> None:
    X, y = make_moons(n_samples=500, noise=0.30, random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("=== DATASET ===")
    print(f"X={X.shape}, counts={np.bincount(y).tolist()}")

    # Baseline GB
    baseline = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
    ).fit(Xtr, ytr)
    base_tr = float(accuracy_score(ytr, baseline.predict(Xtr)))
    base_te = float(accuracy_score(yte, baseline.predict(Xte)))
    print(f"Baseline: train={base_tr:.3f} test={base_te:.3f}")

    # Grid search over key hyperparameters
    param_grid = {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.5],
        "max_depth": [2, 3, 5],
        "subsample": [0.8, 1.0],
    }
    # To keep runtime reasonable, use a smaller grid for demo
    small_grid = {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [2, 3],
    }
    gs = GridSearchCV(
        GradientBoostingClassifier(random_state=42),
        param_grid=small_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
    ).fit(Xtr, ytr)
    print(f"\nBest params: {gs.best_params_}")
    print(f"Best CV score: {gs.best_score_:.4f}")
    best_model = gs.best_estimator_
    best_te = float(accuracy_score(yte, best_model.predict(Xte)))
    print(f"Test score (best): {best_te:.4f}")

    # Early stopping effect
    n_est_list = list(range(10, 501, 10))
    train_scores = []
    val_scores = []
    test_scores = []
    for n in n_est_list:
        m = GradientBoostingClassifier(
            n_estimators=n, learning_rate=0.1, max_depth=3, random_state=42
        ).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        train_scores.append(round(tr, 4))
        test_scores.append(round(te, 4))
    # Find optimal n from test curve
    best_n_idx = int(np.argmax(test_scores))
    best_n = n_est_list[best_n_idx]
    best_test_from_curve = test_scores[best_n_idx]
    print(f"\nEarly stopping: best n_estimators={best_n} (test={best_test_from_curve:.4f})")

    # Compare with subsample < 1.0 (stochastic GB)
    subsample_values = [0.5, 0.7, 0.8, 0.9, 1.0]
    subsample_results = []
    for s in subsample_values:
        m = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.1, max_depth=3, subsample=s, random_state=42
        ).fit(Xtr, ytr)
        tr = float(accuracy_score(ytr, m.predict(Xtr)))
        te = float(accuracy_score(yte, m.predict(Xte)))
        subsample_results.append({
            "subsample": s,
            "train_acc": round(tr, 4),
            "test_acc": round(te, 4),
        })
        print(f"subsample={s:<4} train={tr:.3f} test={te:.3f}")

    payload = {
        "meta": {
            "dataset": "make_moons(n_samples=500, noise=0.30, random_state=42)",
            "split": "75/25 stratify, random_state=42",
            "n_samples": 500,
            "baseline_train": round(base_tr, 4),
            "baseline_test": round(base_te, 4),
            "best_cv_params": gs.best_params_,
            "best_cv_score": round(float(gs.best_score_), 4),
            "best_test_score": round(best_te, 4),
            "early_stopping_best_n": best_n,
            "early_stopping_best_test": round(best_test_from_curve, 4),
        },
        "grid_search_top10": [
            {
                "params": {k: gs.cv_results_["params"][i][k] for k in small_grid},
                "mean_test_score": round(float(gs.cv_results_["mean_test_score"][i]), 4),
            }
            for i in sorted(
                range(len(gs.cv_results_["params"])),
                key=lambda i: gs.cv_results_["mean_test_score"][i],
                reverse=True,
            )[:10]
        ],
        "n_estimators_curve": [
            {"n_estimators": n, "train": t, "test": e}
            for n, t, e in zip(n_est_list, train_scores, test_scores)
        ],
        "subsample_sweep": subsample_results,
    }
    out = HERE / "lesson_7_9_solutions.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out} ({out.stat().st_size} bytes)")

    csv = HERE / "outputs" / "lesson_7_9_metrics.csv"
    with csv.open("w", encoding="utf-8") as f:
        f.write("n_estimators,train,test\n")
        for n, t, e in zip(n_est_list, train_scores, test_scores):
            f.write(f"{n},{t},{e}\n")
        f.write("\nsubsample,train,test\n")
        for r in subsample_results:
            f.write(f"{r['subsample']},{r['train_acc']},{r['test_acc']}\n")
    print(f"Saved: {csv}")

    # Plot 1: Grid search top results
    fig, ax = plt.subplots(figsize=(10, 6))
    best_idx = sorted(
        range(len(gs.cv_results_["params"])),
        key=lambda i: gs.cv_results_["mean_test_score"][i],
        reverse=True,
    )[:10]
    top_params = [
        f"n={gs.cv_results_['params'][i]['n_estimators']} "
        f"lr={gs.cv_results_['params'][i]['learning_rate']} "
        f"d={gs.cv_results_['params'][i]['max_depth']}"
        for i in best_idx
    ]
    top_scores = [round(float(gs.cv_results_["mean_test_score"][i]), 4) for i in best_idx]
    x = np.arange(len(top_params))
    ax.barh(x, top_scores, color="#1f77b4")
    ax.set_yticks(x)
    ax.set_yticklabels(top_params, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("CV accuracy")
    ax.set_title("Lesson 7.9 — Top 10 hyperparameter combinations (3-fold CV)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "01_grid_search.png", dpi=140)
    plt.close(fig)

    # Plot 2: Early stopping curve
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(n_est_list, train_scores, "o-", label="train", color="#1f77b4", markersize=3)
    ax.plot(n_est_list, test_scores, "s-", label="test", color="#ff7f0e", linewidth=2, markersize=3)
    ax.axvline(best_n, color="#d62728", ls="--", label=f"best n={best_n}")
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.7, 1.02)
    ax.set_title("Lesson 7.9 — Early stopping: when to stop adding trees?")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "outputs" / "02_early_stopping.png", dpi=140)
    plt.close(fig)
    print("Saved 2 plots to outputs/")


if __name__ == "__main__":
    main()
