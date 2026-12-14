"""Chapter 5, Lesson 5.2: Hard Margin vs Soft Margin Classification.

Run:
    python lesson_5_2_hard_soft_margin.py

The lesson follows the concepts and Iris example in Chapter 5 of
Hands-On Machine Learning, 3rd edition, then adds a controlled label-conflict
experiment to make soft-margin behavior observable.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import linprog
from sklearn.datasets import load_iris, make_blobs
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

RANDOM_STATE = 42
C_VALUES = [0.01, 0.1, 1, 10, 100]
TOL = 1e-7
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def make_separable_and_conflicted_data():
    """Return a clean separable dataset and a copy with one contradictory label.

    The contradictory sample has exactly the same coordinates as an existing
    Class 0 sample, but is assigned Class 1. Therefore no linear separator can
    satisfy every hard-margin constraint.
    """
    X_clean, y_clean = make_blobs(
        n_samples=60,
        centers=[(-2.0, 0.0), (2.0, 0.0)],
        cluster_std=0.65,
        random_state=RANDOM_STATE,
    )
    class0_indices = np.flatnonzero(y_clean == 0)
    conflict_index = class0_indices[np.argmax(X_clean[class0_indices, 0])]
    conflicting_point = X_clean[conflict_index].copy()

    X_conflict = np.vstack([X_clean, conflicting_point])
    y_conflict = np.append(y_clean, 1)
    return X_clean, y_clean, X_conflict, y_conflict, conflict_index


def hard_margin_feasibility(X: np.ndarray, y01: np.ndarray):
    """Check feasibility of y_i * (w.T @ x_i + b) >= 1 using linear programming.

    SciPy's linprog solves a feasibility problem with unrestricted w and b.
    This is a teaching diagnostic, not the SVM training algorithm.
    """
    y_signed = np.where(y01 == 1, 1.0, -1.0)
    # y_i * (w1*x1 + w2*x2 + b) >= 1
    # becomes -y_i*[x1, x2, 1] @ [w1, w2, b] <= -1.
    A_ub = -y_signed[:, None] * np.column_stack([X, np.ones(len(X))])
    b_ub = -np.ones(len(X))
    result = linprog(
        c=np.zeros(X.shape[1] + 1),
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=[(None, None)] * (X.shape[1] + 1),
        method="highs",
    )
    return result


def train_soft_margin_models(X: np.ndarray, y: np.ndarray):
    rows = []
    models = {}
    signed_y = np.where(y == 1, 1.0, -1.0)

    for C in C_VALUES:
        model = make_pipeline(
            StandardScaler(),
            SVC(kernel="linear", C=C),
        )
        model.fit(X, y)
        scores = model.decision_function(X)
        signed_margin = signed_y * scores
        hinge = np.maximum(0.0, 1.0 - signed_margin)
        svc = model.named_steps["svc"]
        margin_width_scaled = 2.0 / np.linalg.norm(svc.coef_[0])

        rows.append(
            {
                "C": C,
                "training_accuracy": model.score(X, y),
                "margin_violations": int(np.sum(signed_margin < 1.0 - TOL)),
                "misclassified": int(np.sum(signed_margin < -TOL)),
                "support_vectors": int(len(svc.support_vectors_)),
                "support_per_class": svc.n_support_.tolist(),
                "margin_width_standardized": margin_width_scaled,
                "hinge_loss_sum": float(hinge.sum()),
                "squared_hinge_loss_sum": float(np.square(hinge).sum()),
            }
        )
        models[C] = model

    return models, pd.DataFrame(rows)


def raw_space_parameters(model):
    """Convert a StandardScaler + linear SVC decision function to raw X units."""
    scaler = model.named_steps["standardscaler"]
    svc = model.named_steps["svc"]
    w_scaled = svc.coef_[0]
    w_raw = w_scaled / scaler.scale_
    b_raw = float(svc.intercept_[0] - np.dot(w_raw, scaler.mean_))
    return w_raw, b_raw


def plot_soft_margin_comparison(X, y, models, conflict_index, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharex=True, sharey=True)
    x_min, x_max = X[:, 0].min() - 0.8, X[:, 0].max() + 0.8
    y_min, y_max = X[:, 1].min() - 0.8, X[:, 1].max() + 0.8
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    for ax, C in zip(axes, [0.01, 10]):
        model = models[C]
        scores = model.decision_function(grid).reshape(xx.shape)
        ax.contour(
            xx, yy, scores,
            levels=[-1, 0, 1],
            colors="black",
            linestyles=["--", "-", "--"],
            linewidths=[1.5, 2.3, 1.5],
        )
        for cls, color, label in [(0, "tab:blue", "Class 0"), (1, "tab:orange", "Class 1")]:
            mask = y == cls
            ax.scatter(X[mask, 0], X[mask, 1], c=color, label=label,
                       edgecolor="white", linewidth=0.6, s=42, alpha=0.9)

        svc = model.named_steps["svc"]
        support_indices = svc.support_
        ax.scatter(
            X[support_indices, 0], X[support_indices, 1],
            s=155, facecolors="none", edgecolors="black", linewidths=1.5,
            label="Support vectors",
        )
        conflict_point = X[-1]
        ax.scatter(
            [conflict_point[0]], [conflict_point[1]],
            marker="X", s=135, c="crimson", edgecolors="white", linewidths=0.8,
            label="Conflicting-label sample",
        )
        ax.set_title(f"Soft-margin SVM · C={C}")
        ax.set_xlabel("Feature 1")
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)

    axes[0].set_ylabel("Feature 2")
    fig.suptitle("C controls the trade-off between margin width and violations", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig


def plot_iris_example(output_path):
    iris = load_iris(as_frame=True)
    X = iris.data[["petal length (cm)", "petal width (cm)"]].values
    y = (iris.target == 2).astype(int)  # Iris virginica vs. other iris species

    model = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1, random_state=RANDOM_STATE, max_iter=10_000),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    scores = model.decision_function(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.contourf(xx, yy, scores, levels=[-100, 0, 100], alpha=0.12)
    ax.contour(xx, yy, scores, levels=[-1, 0, 1], colors="black",
               linestyles=["--", "-", "--"], linewidths=[1.3, 2, 1.3])
    ax.scatter(X[y == 0, 0], X[y == 0, 1], label="Not Iris virginica",
               s=42, edgecolor="white", linewidth=0.5)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], label="Iris virginica",
               s=42, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Book example: Linear SVM for Iris virginica (C=1)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return model, X, y, fig


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("LESSON 5.2 — HARD MARGIN VS SOFT MARGIN CLASSIFICATION")
    print(f"scikit-learn version: {sklearn.__version__}")
    print("=" * 72)

    X_clean, y_clean, X, y, conflict_index = make_separable_and_conflicted_data()
    print("\n[1] Dataset")
    print(f"Clean dataset shape: {X_clean.shape}; classes: {np.bincount(y_clean)}")
    print(f"Conflicted dataset shape: {X.shape}; classes: {np.bincount(y)}")
    print(f"Contradictory sample duplicates X[{conflict_index}] = {X[-1].round(4).tolist()}")
    print("The duplicated coordinates have opposite labels (0 and 1).")

    print("\n[2] Hard-margin feasibility check")
    clean_feasibility = hard_margin_feasibility(X_clean, y_clean)
    conflict_feasibility = hard_margin_feasibility(X, y)
    print(f"Clean dataset hard-margin feasible: {clean_feasibility.success}")
    print(f"Conflicted dataset hard-margin feasible: {conflict_feasibility.success}")
    if not conflict_feasibility.success:
        print("Reason: the same input coordinates cannot satisfy opposite-label constraints.")

    print("\n[3] Train soft-margin SVMs with different C values")
    models, results = train_soft_margin_models(X, y)
    display_columns = [
        "C", "training_accuracy", "margin_violations", "misclassified",
        "support_vectors", "margin_width_standardized", "hinge_loss_sum",
    ]
    print(results[display_columns].to_string(index=False, formatters={
        "training_accuracy": "{:.3f}".format,
        "margin_width_standardized": "{:.3f}".format,
        "hinge_loss_sum": "{:.3f}".format,
    }))
    results.to_csv(OUTPUT_DIR / "soft_margin_metrics.csv", index=False)

    print("\n[4] Book's Iris example: StandardScaler + LinearSVC(C=1)")
    iris_model, iris_X, iris_y, iris_fig = plot_iris_example(
        OUTPUT_DIR / "01_iris_virginica_linear_svm.png"
    )
    print(f"Training accuracy: {iris_model.score(iris_X, iris_y):.3f}")
    print("Pipeline: StandardScaler -> LinearSVC(C=1, max_iter=10000)")

    print("\n[5] Save C comparison visualization")
    comparison_fig = plot_soft_margin_comparison(
        X, y, models, conflict_index,
        OUTPUT_DIR / "02_soft_margin_C_comparison.png",
    )
    print(f"Saved figures and CSV to: {OUTPUT_DIR}")
    print("Close the plot windows to finish the script.")
    plt.show()


if __name__ == "__main__":
    main()
