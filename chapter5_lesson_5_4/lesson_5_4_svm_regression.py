"""Lesson 5.4 — SVM Regression.

Run:
    python lesson_5_4_svm_regression.py

Book-aligned core:
- LinearSVR with epsilon-insensitive regression (epsilon=0.5 example)
- SVR with a second-degree polynomial kernel (C=0.01, epsilon=0.1)
- Compare smaller/larger C for nonlinear SVR

This lesson uses deterministic synthetic datasets so it runs offline and quickly.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR, SVR

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
N_SAMPLES = 160
EPSILONS = [0.1, 0.5, 1.2]
LINEAR_C_VALUES = [0.1, 1.0, 10.0]
POLY_C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
POLY_EPSILONS = [0.1, 0.5, 1.0]
TOL = 1e-7


def make_datasets():
    """Generate linear and quadratic regression data; fixed seed for reproducibility."""
    rng = np.random.default_rng(RANDOM_STATE)

    X_linear = np.sort(rng.uniform(0, 5, size=(N_SAMPLES, 1)), axis=0)
    y_linear = 2.0 + 3.0 * X_linear[:, 0] + rng.normal(0, 0.7, N_SAMPLES)

    X_quad = np.sort(rng.uniform(-1, 1, size=(N_SAMPLES, 1)), axis=0)
    y_quad = 0.2 + 0.1 * X_quad[:, 0] + 0.5 * X_quad[:, 0] ** 2
    y_quad += rng.normal(0, 0.10, N_SAMPLES)
    return X_linear, y_linear, X_quad, y_quad


def make_linear_model(C=1.0, epsilon=0.5):
    return make_pipeline(
        StandardScaler(),
        LinearSVR(C=C, epsilon=epsilon, max_iter=100_000,
                  random_state=RANDOM_STATE, dual="auto")
    )


def make_poly_model(C=0.01, epsilon=0.1):
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="poly", degree=2, C=C, epsilon=epsilon)
    )


def metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def evaluate_holdout(X, y, kind):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    rows = []
    if kind == "linear":
        configs = [(C, eps) for C in LINEAR_C_VALUES for eps in EPSILONS]
        for C, eps in configs:
            model = make_linear_model(C=C, epsilon=eps)
            model.fit(X_train, y_train)
            train_m = metrics(y_train, model.predict(X_train))
            test_m = metrics(y_test, model.predict(X_test))
            rows.append({
                "dataset": "linear",
                "model": "LinearSVR",
                "C": C,
                "epsilon": eps,
                "degree": "",
                "train_mae": train_m["mae"],
                "train_rmse": train_m["rmse"],
                "test_mae": test_m["mae"],
                "test_rmse": test_m["rmse"],
                "train_samples": len(X_train),
                "test_samples": len(X_test),
            })
    elif kind == "quadratic":
        configs = [(C, eps) for C in POLY_C_VALUES for eps in POLY_EPSILONS]
        for C, eps in configs:
            model = make_poly_model(C=C, epsilon=eps)
            model.fit(X_train, y_train)
            train_m = metrics(y_train, model.predict(X_train))
            test_m = metrics(y_test, model.predict(X_test))
            rows.append({
                "dataset": "quadratic",
                "model": "SVR(kernel='poly')",
                "C": C,
                "epsilon": eps,
                "degree": 2,
                "train_mae": train_m["mae"],
                "train_rmse": train_m["rmse"],
                "test_mae": test_m["mae"],
                "test_rmse": test_m["rmse"],
                "train_samples": len(X_train),
                "test_samples": len(X_test),
            })
    else:
        raise ValueError("kind must be 'linear' or 'quadratic'")
    return rows


def plot_dataset(X, y, title, filename):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.scatter(X[:, 0], y, s=27, alpha=0.78)
    ax.set(title=title, xlabel="Feature x", ylabel="Target y")
    ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_linear_epsilon(X, y):
    x_grid = np.linspace(X.min() - 0.1, X.max() + 0.1, 500).reshape(-1, 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, eps in zip(axes, EPSILONS):
        model = make_linear_model(C=1.0, epsilon=eps)
        model.fit(X, y)
        pred = model.predict(x_grid)
        fitted_train = model.predict(X)
        active = np.abs(y - fitted_train) > eps + TOL
        ax.fill_between(
            x_grid[:, 0], pred - eps, pred + eps,
            alpha=0.18, label="ε-tube"
        )
        ax.plot(x_grid[:, 0], pred, linewidth=2, label="SVR prediction")
        ax.scatter(X[~active, 0], y[~active], s=20, alpha=0.55, label="Inside tube")
        ax.scatter(X[active, 0], y[active], s=24, alpha=0.85,
                   facecolors="none", edgecolors="black", label="Outside tube")
        ax.set_title(f"LinearSVR · ε={eps:g} · C=1")
        ax.set_xlabel("x")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("y")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Epsilon-insensitive tube: residuals inside the tube incur no loss", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "02_linear_svr_epsilon_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_poly_C(X, y):
    x_grid = np.linspace(X.min() - 0.1, X.max() + 0.1, 500).reshape(-1, 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, C in zip(axes, [0.001, 0.01, 10.0]):
        model = make_poly_model(C=C, epsilon=0.1)
        model.fit(X, y)
        pred = model.predict(x_grid)
        ax.plot(x_grid[:, 0], pred, linewidth=2, label="SVR prediction")
        ax.scatter(X[:, 0], y, s=22, alpha=0.6, label="Training samples")
        sv = model.named_steps["svr"].support_
        ax.scatter(X[sv, 0], y[sv], s=65, facecolors="none",
                   edgecolors="black", linewidths=1.2, label="Support vectors")
        ax.set_title(f"Polynomial SVR · degree=2 · C={C:g} · ε=0.1")
        ax.set_xlabel("x")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("y")
    axes[0].legend(fontsize=8)
    fig.suptitle("C controls the penalty for points outside the epsilon tube", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "04_polynomial_svr_C_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def build_interactive_payload(X_lin, y_lin, X_quad, y_quad):
    payload = {"linear": {}, "quadratic": {}}

    # Fit on full toy datasets for a visual lab; separate hold-out metrics are reported elsewhere.
    x_lin_grid = np.linspace(X_lin.min() - 0.15, X_lin.max() + 0.15, 320)
    for C in LINEAR_C_VALUES:
        for eps in EPSILONS:
            model = make_linear_model(C=C, epsilon=eps)
            model.fit(X_lin, y_lin)
            pred = model.predict(x_lin_grid.reshape(-1, 1))
            train_pred = model.predict(X_lin)
            active_idx = np.flatnonzero(np.abs(y_lin - train_pred) > eps + TOL).tolist()
            key = f"{C:g}|{eps:g}"
            payload["linear"][key] = {
                "C": C, "epsilon": eps,
                "x_grid": np.round(x_lin_grid, 6).tolist(),
                "pred": np.round(pred, 6).tolist(),
                "active_indices": active_idx,
                "train_mae": round(metrics(y_lin, train_pred)["mae"], 4),
                "n_active": len(active_idx),
            }

    x_q_grid = np.linspace(X_quad.min() - 0.15, X_quad.max() + 0.15, 320)
    for C in POLY_C_VALUES:
        for eps in POLY_EPSILONS:
            model = make_poly_model(C=C, epsilon=eps)
            model.fit(X_quad, y_quad)
            svr = model.named_steps["svr"]
            pred = model.predict(x_q_grid.reshape(-1, 1))
            key = f"{C:g}|{eps:g}"
            payload["quadratic"][key] = {
                "C": C, "epsilon": eps, "degree": 2,
                "x_grid": np.round(x_q_grid, 6).tolist(),
                "pred": np.round(pred, 6).tolist(),
                "support_indices": svr.support_.astype(int).tolist(),
                "train_mae": round(metrics(y_quad, model.predict(X_quad))["mae"], 4),
                "n_support": int(len(svr.support_)),
            }
    payload["data"] = {
        "linear": {
            "X": np.round(X_lin[:, 0], 6).tolist(),
            "y": np.round(y_lin, 6).tolist(),
        },
        "quadratic": {
            "X": np.round(X_quad[:, 0], 6).tolist(),
            "y": np.round(y_quad, 6).tolist(),
        }
    }
    payload["settings"] = {
        "linear_C": LINEAR_C_VALUES,
        "linear_epsilons": EPSILONS,
        "poly_C": POLY_C_VALUES,
        "poly_epsilons": POLY_EPSILONS,
    }
    return payload


def main():
    X_lin, y_lin, X_quad, y_quad = make_datasets()

    print("Lesson 5.4 — SVM Regression")
    print(f"Linear dataset: X={X_lin.shape}, y={y_lin.shape}")
    print(f"Quadratic dataset: X={X_quad.shape}, y={y_quad.shape}")

    linear_rows = evaluate_holdout(X_lin, y_lin, "linear")
    poly_rows = evaluate_holdout(X_quad, y_quad, "quadratic")
    all_rows = linear_rows + poly_rows

    print("\nLinearSVR — hold-out results (75% train / 25% test)")
    print(f"{'C':<8}{'epsilon':<10}{'Train MAE':<12}{'Test MAE':<12}{'Test RMSE':<12}")
    for r in linear_rows:
        print(f"{r['C']:<8g}{r['epsilon']:<10g}{r['train_mae']:<12.4f}{r['test_mae']:<12.4f}{r['test_rmse']:<12.4f}")

    print("\nPolynomial SVR — hold-out results (75% train / 25% test)")
    print(f"{'C':<8}{'epsilon':<10}{'Train MAE':<12}{'Test MAE':<12}{'Test RMSE':<12}")
    for r in poly_rows:
        print(f"{r['C']:<8g}{r['epsilon']:<10g}{r['train_mae']:<12.4f}{r['test_mae']:<12.4f}{r['test_rmse']:<12.4f}")

    metrics_path = OUT / "lesson_5_4_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    plot_dataset(X_lin, y_lin, "Synthetic linear regression dataset", "01_linear_dataset.png")
    plot_linear_epsilon(X_lin, y_lin)
    plot_dataset(X_quad, y_quad, "Synthetic quadratic regression dataset", "03_quadratic_dataset.png")
    plot_poly_C(X_quad, y_quad)

    payload = build_interactive_payload(X_lin, y_lin, X_quad, y_quad)
    json_path = HERE / "lesson_5_4_solutions.json"
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved interactive payload: {json_path}")
    print("Saved plots:")
    for path in sorted(OUT.glob("*.png")):
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()
