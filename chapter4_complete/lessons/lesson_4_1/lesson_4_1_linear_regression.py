#!/usr/bin/env python3
"""Chapter 4 Lesson 4.1: Linear Regression and the Normal Equation.

Reproduces the small synthetic dataset used in Hands-On Machine Learning 3e,
then compares the Normal Equation, SVD least squares, pseudoinverse, and
scikit-learn's LinearRegression.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import add_dummy_feature

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Generate the book's 100-point noisy linear dataset (seed 42)."""
    rng = np.random.RandomState(42)
    m = 100
    X = 2 * rng.rand(m, 1)
    y = 4 + 3 * X + rng.randn(m, 1)
    return X, y


def fit_methods(X: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    X_b = add_dummy_feature(X)

    # Textbook Normal Equation: theta = (X^T X)^(-1) X^T y.
    # Use solve rather than explicitly forming the inverse in actual code.
    theta_normal = np.linalg.solve(X_b.T @ X_b, X_b.T @ y)

    # Least squares uses SVD internally and is robust to rank-deficient inputs.
    theta_lstsq, residuals, rank, singular_values = np.linalg.lstsq(X_b, y, rcond=1e-6)

    # Moore-Penrose pseudoinverse; also based on an SVD implementation.
    theta_pinv = np.linalg.pinv(X_b) @ y

    sklearn_model = LinearRegression()
    sklearn_model.fit(X, y)
    theta_sklearn = np.vstack([sklearn_model.intercept_.reshape(1, 1), sklearn_model.coef_.reshape(-1, 1)])

    return {
        "normal_equation": theta_normal,
        "lstsq_svd": theta_lstsq,
        "pseudoinverse": theta_pinv,
        "sklearn": theta_sklearn,
        "singular_values": singular_values,
        "rank": np.array([rank]),
        "residuals": residuals,
    }


def plot_fit(X: np.ndarray, y: np.ndarray, theta: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(X[:, 0], y[:, 0], alpha=0.8, label="Training samples")
    x_line = np.linspace(0, 2, 200).reshape(-1, 1)
    y_line = theta[0, 0] + theta[1, 0] * x_line[:, 0]
    ax.plot(x_line[:, 0], y_line, linewidth=2.3, label="Fitted linear model")
    ax.set(title="Linear Regression: fitted line", xlabel="Feature x", ylabel="Target y")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_cost_contours(X: np.ndarray, y: np.ndarray, theta: np.ndarray, path: Path) -> None:
    X_b = add_dummy_feature(X)
    t0 = np.linspace(theta[0, 0] - 2.0, theta[0, 0] + 2.0, 120)
    t1 = np.linspace(theta[1, 0] - 2.0, theta[1, 0] + 2.0, 120)
    T0, T1 = np.meshgrid(t0, t1)
    pred = T0[..., None] + T1[..., None] * X_b[None, None, :, 1]
    mse = np.mean((pred - y.reshape(1, 1, -1)) ** 2, axis=2)

    fig, ax = plt.subplots(figsize=(8, 6))
    levels = np.geomspace(max(float(mse.min()), 1e-4), float(mse.max()), 18)
    cs = ax.contour(T0, T1, mse, levels=levels)
    ax.clabel(cs, inline=True, fontsize=7)
    ax.scatter(theta[0, 0], theta[1, 0], marker="*", s=180, label="Normal Equation optimum")
    ax.set(title="MSE cost contours in parameter space", xlabel=r"$\theta_0$ (intercept)", ylabel=r"$\theta_1$ (weight)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show-data", action="store_true", help="Print generated dataset preview")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    X, y = make_dataset()
    fits = fit_methods(X, y)
    theta = fits["normal_equation"]

    rows = []
    X_b = add_dummy_feature(X)
    for name in ("normal_equation", "lstsq_svd", "pseudoinverse", "sklearn"):
        t = fits[name]
        predictions = X_b @ t
        mse = float(np.mean((predictions - y) ** 2))
        rows.append({
            "method": name,
            "theta_0_intercept": float(t[0, 0]),
            "theta_1_weight": float(t[1, 0]),
            "training_mse": mse,
            "max_abs_prediction_difference_vs_normal": float(np.max(np.abs(predictions - X_b @ theta))),
        })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "linear_regression_methods.csv", index=False)
    plot_fit(X, y, theta, OUT / "01_linear_regression_fit.png")
    plot_cost_contours(X, y, theta, OUT / "02_mse_cost_contours.png")

    summary = {
        "samples": int(len(X)),
        "features": int(X.shape[1]),
        "normal_equation_theta": theta.flatten().tolist(),
        "training_mse": float(np.mean((X_b @ theta - y) ** 2)),
        "max_method_prediction_difference": float(metrics["max_abs_prediction_difference_vs_normal"].max()),
        "matrix_rank": int(fits["rank"][0]),
        "singular_values": fits["singular_values"].tolist(),
    }
    (HERE / "lesson_4_1_solutions.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Chapter 4 — Lesson 4.1 ===")
    print(f"X shape: {X.shape}; y shape: {y.shape}")
    print("Normal Equation theta [intercept, weight]:", theta.flatten())
    print("Training MSE:", summary["training_mse"])
    print("Max prediction difference among methods:", summary["max_method_prediction_difference"])
    print("\nMethod comparison:")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.10f}"))
    if args.show_data:
        print("\nFirst five samples:")
        print(pd.DataFrame({"x": X[:5, 0], "y": y[:5, 0]}).to_string(index=False))
    print(f"\nOutputs saved to: {OUT}")


if __name__ == "__main__":
    main()
