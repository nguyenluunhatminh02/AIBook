"""Lesson 5.3 — Nonlinear SVM Classification.

Book-aligned examples from Hands-On Machine Learning (3rd Edition):
- make_moons + PolynomialFeatures(degree=3) + StandardScaler + LinearSVC(C=10)
- Polynomial SVC: degree=3, coef0=1, C=5
- Gaussian RBF SVC example: gamma=5, C=0.001

Additional learning experiments:
- hold-out evaluation (train/test split)
- compare C/gamma values for RBF and polynomial kernels
- visualize Gaussian RBF similarity features around two landmarks

Run:
    python lesson_5_3_nonlinear_svm.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import LinearSVC, SVC

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
N_SAMPLES = 300
NOISE = 0.20
C_GRID = [0.1, 1.0, 5.0]
GAMMA_GRID = [0.1, 0.5, 1.0, 5.0]


def make_data():
    X, y = make_moons(n_samples=N_SAMPLES, noise=NOISE, random_state=RANDOM_STATE)
    return X, y


def make_book_models():
    """Return the three nonlinear-classification pipelines used in the lesson."""
    return {
        "linear_baseline": make_pipeline(
            StandardScaler(),
            LinearSVC(C=10, max_iter=10_000, random_state=RANDOM_STATE),
        ),
        "polynomial_features": make_pipeline(
            PolynomialFeatures(degree=3, include_bias=False),
            StandardScaler(),
            LinearSVC(C=10, max_iter=10_000, random_state=RANDOM_STATE),
        ),
        "polynomial_kernel": make_pipeline(
            StandardScaler(),
            SVC(kernel="poly", degree=3, coef0=1, C=5),
        ),
        "rbf_kernel": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", gamma=1, C=1),
        ),
        "rbf_book_config": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", gamma=5, C=0.001),
        ),
    }


def evaluate_holdout(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    rows = []
    for name, model in make_book_models().items():
        model.fit(X_train, y_train)
        rows.append({
            "model": name,
            "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
            "test_accuracy": accuracy_score(y_test, model.predict(X_test)),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        })

    # Additional RBF grid: vary gamma while holding C fixed, then C while holding gamma fixed.
    for gamma in GAMMA_GRID:
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma=gamma, C=1.0))
        model.fit(X_train, y_train)
        rows.append({
            "model": f"rbf_gamma_{gamma}_C_1",
            "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
            "test_accuracy": accuracy_score(y_test, model.predict(X_test)),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        })
    return rows


def fit_visual_models(X, y):
    """Fit models on the full toy dataset for visualizing their learned boundaries."""
    models = make_book_models()
    for model in models.values():
        model.fit(X, y)
    return models


def decision_grid(model, X, resolution=260, pad=0.35):
    x_min, x_max = X[:, 0].min() - pad, X[:, 0].max() + pad
    y_min, y_max = X[:, 1].min() - pad, X[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                         np.linspace(y_min, y_max, resolution))
    mesh = np.c_[xx.ravel(), yy.ravel()]
    zz = model.decision_function(mesh).reshape(xx.shape)
    return xx, yy, zz


def plot_dataset(X, y):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=28, alpha=0.85, label="Class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=28, alpha=0.85, label="Class 1")
    ax.set(title="Two Moons dataset — not linearly separable", xlabel="Feature 1", ylabel="Feature 2")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_moons_dataset.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(models, X, y):
    names = ["linear_baseline", "polynomial_features", "polynomial_kernel", "rbf_kernel"]
    titles = [
        "Linear SVM baseline",
        "Polynomial features + LinearSVC",
        "Polynomial kernel (degree=3)",
        "Gaussian RBF (gamma=1, C=1)",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, name, title in zip(axes.ravel(), names, titles):
        xx, yy, zz = decision_grid(models[name], X)
        ax.contourf(xx, yy, zz >= 0, levels=[-0.5, 0.5, 1.5], alpha=0.22)
        ax.contour(xx, yy, zz, levels=[0], linewidths=2)
        ax.scatter(X[y == 0, 0], X[y == 0, 1], s=18, label="Class 0")
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=18, label="Class 1")
        ax.set_title(title)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.15)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Decision boundaries on the same Two Moons dataset", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "02_decision_boundary_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def rbf_similarity(x, landmark, gamma):
    return np.exp(-gamma * (np.asarray(x) - landmark) ** 2)


def plot_similarity_features():
    x = np.linspace(-4.0, 3.0, 400)
    landmarks = [-2.0, 1.0]
    gamma = 0.3
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for landmark in landmarks:
        ax.plot(x, rbf_similarity(x, landmark, gamma), label=f"Landmark x={landmark:g}")
        ax.axvline(landmark, linestyle="--", alpha=0.4)
    x0 = -1.0
    vals = [float(rbf_similarity(x0, lm, gamma)) for lm in landmarks]
    ax.scatter([x0, x0], vals, s=65, zorder=3)
    ax.annotate(f"x=-1 → ({vals[0]:.2f}, {vals[1]:.2f})", xy=(x0, vals[0]),
                xytext=(-3.8, 0.83), arrowprops={"arrowstyle": "->"})
    ax.set(title="Gaussian RBF similarity features (gamma=0.3)",
           xlabel="Original feature x", ylabel="Similarity (0 to 1)", ylim=(-0.04, 1.05))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "03_similarity_features.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    return vals


def plot_rbf_gamma_grid(X, y):
    gammas = [0.1, 0.5, 1.0, 5.0]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, gamma in zip(axes.ravel(), gammas):
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma=gamma, C=1.0))
        model.fit(X, y)
        xx, yy, zz = decision_grid(model, X)
        ax.contourf(xx, yy, zz >= 0, levels=[-0.5, 0.5, 1.5], alpha=0.22)
        ax.contour(xx, yy, zz, levels=[0], linewidths=2)
        ax.scatter(X[y == 0, 0], X[y == 0, 1], s=18)
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=18)
        ax.set_title(f"RBF SVM · gamma={gamma:g} · C=1")
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid(alpha=0.15)
    fig.suptitle("Gamma controls the width of each RBF influence", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "04_rbf_gamma_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def serialize_kernel_model(model_pipeline, kernel_name, C, gamma_value, X, y):
    scaler = model_pipeline.named_steps["standardscaler"]
    svc = model_pipeline.named_steps["svc"]
    return {
        "kernel": kernel_name,
        "C": float(C),
        "gamma": float(gamma_value),
        "degree": int(svc.degree),
        "coef0": float(svc.coef0),
        "actual_gamma": float(svc._gamma),
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
        "support_vectors_scaled": np.round(svc.support_vectors_, 12).tolist(),
        "dual_coef": np.round(svc.dual_coef_[0], 14).tolist(),
        "intercept": float(svc.intercept_[0]),
        "support_vectors_raw": np.round(scaler.inverse_transform(svc.support_vectors_), 12).tolist(),
        "support_indices": [int(v) for v in svc.support_],
        "train_accuracy": round(float(model_pipeline.score(X, y)), 4),
    }


def build_interactive_payload(X, y):
    models: dict[str, Any] = {}
    for kernel in ["rbf", "poly"]:
        for C in C_GRID:
            for gamma in GAMMA_GRID:
                pipe = make_pipeline(
                    StandardScaler(),
                    SVC(kernel=kernel, C=C, gamma=gamma,
                        degree=3, coef0=1 if kernel == "poly" else 0),
                )
                pipe.fit(X, y)
                key = f"{kernel}|{C:g}|{gamma:g}"
                models[key] = serialize_kernel_model(pipe, kernel, C, gamma, X, y)
    return {
        "points": [[round(float(a), 6), round(float(b), 6), int(lbl)] for (a, b), lbl in zip(X, y)],
        "models": models,
        "C_values": C_GRID,
        "gamma_values": GAMMA_GRID,
        "bounds": {
            "x_min": float(X[:, 0].min() - 0.35),
            "x_max": float(X[:, 0].max() + 0.35),
            "y_min": float(X[:, 1].min() - 0.35),
            "y_max": float(X[:, 1].max() + 0.35),
        },
    }


def write_metrics(rows):
    path = OUT / "lesson_5_3_metrics.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    X, y = make_data()
    print(f"Dataset: make_moons(n_samples={N_SAMPLES}, noise={NOISE}, random_state={RANDOM_STATE})")
    print(f"Shape: X={X.shape}, y={y.shape}; class counts={np.bincount(y).tolist()}")

    rows = evaluate_holdout(X, y)
    print("\nHold-out comparison (75% train / 25% test)")
    print(f"{'Model':<30} {'Train acc':>10} {'Test acc':>10}")
    print("-" * 54)
    for row in rows:
        print(f"{row['model']:<30} {row['train_accuracy']:>10.3f} {row['test_accuracy']:>10.3f}")
    metrics_path = write_metrics(rows)

    # Polynomial feature expansion shape: 2 original dimensions -> 9 non-bias features.
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X_poly = poly.fit_transform(X)
    print(f"\nPolynomialFeatures(degree=3, include_bias=False): {X.shape[1]} -> {X_poly.shape[1]} features")
    print("Generated feature names:", poly.get_feature_names_out(["x1", "x2"]).tolist())

    # Similarity features from the book's illustrative 1D example.
    values = plot_similarity_features()
    print("\nRBF similarity features at x=-1, landmarks [-2, 1], gamma=0.3:")
    print(f"  to landmark -2: {values[0]:.4f} (approximately 0.74)")
    print(f"  to landmark +1: {values[1]:.4f} (approximately 0.30)")

    visual_models = fit_visual_models(X, y)
    plot_dataset(X, y)
    plot_model_comparison(visual_models, X, y)
    plot_rbf_gamma_grid(X, y)

    payload = build_interactive_payload(X, y)
    json_path = HERE / "lesson_5_3_solutions.json"
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved interactive model parameters: {json_path.name}")
    print("Saved plots:")
    for p in sorted(OUT.glob("*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
