"""Lesson 5.2 — Hard Margin vs Soft Margin Classification.

Run:
    python lesson_5_2_hard_soft_margin.py

Outputs:
    - Hard Margin feasibility check (infeasible on contradictory labels)
    - Experiment A: Iris workflow (StandardScaler + LinearSVC)
    - Experiment B: C comparison on a contradictory-label dataset
    - lesson_5_2_metrics.csv      (Experiment B table)
    - lesson_5_2_solutions.json   (precomputed solutions for the interactive HTML)

Conventions (same as Lesson 5.1):
    - raw SVC(kernel="linear"), no scaling, random_state=42 blobs
    - margin violation: y*f < 1 - TOL ; misclassification: y*f < -TOL ; TOL = 1e-7
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris, make_blobs
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

TOL = 1e-7
C_GRID = [0.01, 0.1, 1, 10, 100]
HERE = Path(__file__).resolve().parent


def make_datasets():
    """Clean 60-point dataset + contradictory-label extension (61 points).

    The contradictory point duplicates the FIRST class-0 point exactly
    (identical coordinates) but carries label 1.
    """
    X, y = make_blobs(
        n_samples=60,
        centers=[(-2.0, 0.0), (2.0, 0.0)],
        cluster_std=0.7,
        random_state=42,
    )
    idx = int(np.flatnonzero(y == 0)[0])
    X_contra = np.vstack([X, X[idx]])   # identical coordinates ...
    y_contra = np.append(y, 1)          # ... but labeled class 1
    return X, y, X_contra, y_contra, idx


def signed_margins(model, X, y):
    """y_i * f(x_i), labels {0,1} mapped to {-1,+1}."""
    return np.where(y == 1, 1.0, -1.0) * model.decision_function(X)


def hard_margin_feasibility(X, y):
    """Identical x with opposite labels => hard margin constraints contradict."""
    print("Hard Margin feasibility check")
    print("=" * 46)
    feasible = True
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            if np.allclose(X[i], X[j]) and y[i] != y[j]:
                feasible = False
                print(f"Conflict: index {i} (label {int(y[i])}) vs index {j} (label {int(y[j])})")
                print(f"  identical x = {np.round(X[i], 3).tolist()}")
                print("  t=+1 requires  w*x + b >= 1")
                print("  t=-1 requires  w*x + b <= -1")
                print("  => impossible: 1 <= w*x + b <= -1")
    if feasible:
        print("No conflicting duplicates found: hard margin MAY be feasible.")
    else:
        print("Conclusion: hard margin is INFEASIBLE on this dataset.")
    return feasible


def experiment_a():
    """Book workflow: StandardScaler + LinearSVC(C=1, loss='hinge') on Iris."""
    iris = load_iris()
    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1, loss="hinge", max_iter=10000),
    )
    clf.fit(iris.data, iris.target)
    acc = float(clf.score(iris.data, iris.target))
    print(f"\nExperiment A - Iris (StandardScaler + LinearSVC(C=1, loss='hinge'))")
    print(f"Train accuracy: {acc:.4f}")
    return acc


def experiment_b(X, y, dup_base_idx):
    """C comparison on the contradictory dataset; writes CSV + solutions JSON."""
    rows, solutions = [], []
    print("\nExperiment B - Soft margin on contradictory labels")
    header = f"{'C':<7}{'Violations':<12}{'Misclassified':<16}{'Support vectors':<18}{'Train acc'}"
    print(header)
    print("-" * len(header))
    for C in C_GRID:
        model = SVC(kernel="linear", C=C)
        model.fit(X, y)
        s = signed_margins(model, X, y)
        viol = int(np.sum(s < 1 - TOL))
        mis = int(np.sum(s < -TOL))
        n_sv = len(model.support_vectors_)
        acc = float(model.score(X, y))
        rows.append([C, viol, mis, n_sv, f"{acc:.4f}"])
        print(f"{C:<7}{viol:<12}{mis:<16}{n_sv:<18}{acc:.4f}")
        solutions.append(
            {
                "C": C,
                "w": [round(float(v), 10) for v in model.coef_[0]],
                "b": round(float(model.intercept_[0]), 10),
                "sv_indices": [int(i) for i in model.support_],
                "violations": viol,
                "misclassified": mis,
                "n_support": n_sv,
                "train_acc": round(acc, 4),
                "signed_margins": [round(float(v), 10) for v in s],
            }
        )

    csv_path = HERE / "lesson_5_2_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["C", "margin_violations", "misclassified", "support_vectors", "training_accuracy"])
        writer.writerows(rows)
    print(f"\nMetrics written to {csv_path.name}")

    payload = {
        "points": [
            [round(float(a), 4), round(float(b_), 4), int(lbl)]
            for (a, b_), lbl in zip(X, y)
        ],
        "contradictory": {"base_idx": int(dup_base_idx), "dup_idx": len(y) - 1},
        "tol": TOL,
        "solutions": solutions,
    }
    json_path = HERE / "lesson_5_2_solutions.json"
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Solutions written to {json_path.name}")
    return solutions


def plot_dataset(X_clean, y_clean, X_contra, idx):
    """Scatter of the contradictory dataset; the duplicated pair is ringed."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))
    mask0 = np.append(y_clean, 1) == 0
    mask1 = np.append(y_clean, 1) == 1
    ax.scatter(X_contra[mask0, 0], X_contra[mask0, 1], c="#1f77b4", s=55, label="Class 0")
    ax.scatter(X_contra[mask1, 0], X_contra[mask1, 1], c="#ff7f0e", s=55, label="Class 1")
    pair = [idx, len(X_contra) - 1]
    ax.scatter(
        X_contra[pair, 0], X_contra[pair, 1],
        s=220, facecolors="none", edgecolors="#d62728", linewidths=2.2,
        label="Contradictory pair (same x, opposite labels)",
    )
    ax.annotate(
        "duplicate: same x,\nlabel 0 vs label 1",
        xy=(X_contra[idx, 0], X_contra[idx, 1]),
        xytext=(-3.4, 1.6),
        arrowprops=dict(arrowstyle="->", color="#d62728"),
        fontsize=10, color="#d62728",
    )
    ax.set(title="Contradictory-label dataset: hard margin is infeasible (61 points)",
           xlabel="Feature 1", ylabel="Feature 2")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()


def main() -> None:
    X_clean, y_clean, X_contra, y_contra, idx = make_datasets()
    print(f"Dataset: {len(X_clean)} clean points + 1 contradictory duplicate = {len(X_contra)} points")
    print(f"Duplicated point: index {idx} (class 0) re-labeled as class 1 at index {len(y_contra) - 1}")

    hard_margin_feasibility(X_contra, y_contra)

    # Numerical proof: no finite C removes the forced misclassification.
    hard = SVC(kernel="linear", C=1e6).fit(X_contra, y_contra)
    s = signed_margins(hard, X_contra, y_contra)
    print(f"Numerical proof: even C=1e6 still misclassifies {int(np.sum(s < -TOL))} point(s).")

    experiment_a()
    experiment_b(X_contra, y_contra, idx)

    plot_dataset(X_clean, y_clean, X_contra, idx)


if __name__ == "__main__":
    main()
