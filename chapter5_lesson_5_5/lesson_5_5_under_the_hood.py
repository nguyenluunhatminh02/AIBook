"""Lesson 5.5 — Under the Hood of Linear SVM Classifiers.

Book-aligned topics from Hands-On Machine Learning, 3rd Edition, Chapter 5:
- decision function and margin geometry
- primal hard-margin and soft-margin optimization
- hinge and squared-hinge losses
- dual problem, Lagrange multipliers, support vectors
- kernelized prediction and the polynomial kernel trick

The numerical QP experiments use SciPy SLSQP as an educational solver and are
cross-checked against scikit-learn's SVC(kernel='linear').
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import accuracy_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
TOL = 1e-6
C_VALUES = [0.05, 0.2, 1.0, 5.0]


def make_separable_data(n_per_class: int = 24):
    """Two compact, clearly linearly separable clusters."""
    rng = np.random.default_rng(RANDOM_STATE)
    X0 = np.column_stack([
        rng.normal(-2.0, 0.34, n_per_class),
        rng.normal(0.0, 0.78, n_per_class),
    ])
    X1 = np.column_stack([
        rng.normal(2.0, 0.34, n_per_class),
        rng.normal(0.0, 0.78, n_per_class),
    ])
    X = np.vstack([X0, X1])
    y = np.r_[np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)]
    t = 2 * y - 1
    return X, y, t


def make_noisy_data():
    """Start from separated clusters, then add contradictory-label observations."""
    X, y, t = make_separable_data(24)
    # Same coordinates with opposite labels make a zero-violation hard margin impossible.
    X_extra = np.array([[0.0, 0.0], [0.0, 0.0], [0.12, 0.24], [-0.12, -0.24]])
    y_extra = np.array([0, 1, 0, 1], dtype=int)
    Xn = np.vstack([X, X_extra])
    yn = np.r_[y, y_extra]
    tn = 2 * yn - 1
    return Xn, yn, tn


def decision(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return X @ w + b


def solve_primal_hard(X: np.ndarray, t: np.ndarray) -> dict[str, Any]:
    """Solve min 1/2||w||^2 s.t. t_i(w^T x_i+b)>=1 using SLSQP."""
    n_features = X.shape[1]
    x0 = np.r_[np.array([1.0, 0.0])[:n_features], 0.0]

    def objective(theta):
        w = theta[:n_features]
        return 0.5 * float(w @ w)

    def objective_jac(theta):
        return np.r_[theta[:n_features], np.zeros(1)]

    A = np.column_stack([X, np.ones(len(X))])

    def constraints(theta):
        return t * (A @ theta) - 1.0

    def constraints_jac(theta):
        return t[:, None] * A

    result = minimize(
        objective, x0, jac=objective_jac, method="SLSQP",
        constraints=[{"type": "ineq", "fun": constraints, "jac": constraints_jac}],
        options={"maxiter": 3000, "ftol": 1e-12, "disp": False},
    )
    if not result.success or np.min(constraints(result.x)) < -2e-5:
        raise RuntimeError(f"Hard-margin primal solver failed: {result.message}; min constraint={np.min(constraints(result.x))}")
    return {"w": result.x[:n_features], "b": float(result.x[-1]),
            "objective": float(result.fun), "success": bool(result.success),
            "min_margin_constraint": float(np.min(constraints(result.x)))}


def dual_q_matrix(X: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.outer(t, t) * (X @ X.T)


def solve_dual(X: np.ndarray, t: np.ndarray, C: float | None = None) -> dict[str, Any]:
    """Solve the SVM dual. C=None is hard margin; finite C is soft margin."""
    Q = dual_q_matrix(X, t)
    m = len(t)

    def objective(alpha):
        return 0.5 * float(alpha @ Q @ alpha) - float(np.sum(alpha))

    def jac(alpha):
        return Q @ alpha - np.ones(m)

    constraints = [{"type": "eq", "fun": lambda a: float(t @ a),
                    "jac": lambda a: t.astype(float)}]
    bounds = [(0.0, None if C is None else float(C)) for _ in range(m)]
    # Balanced classes make a constant positive initialization feasible for the equality constraint.
    alpha0 = np.full(m, 1e-3, dtype=float)
    result = minimize(
        objective, alpha0, jac=jac, method="SLSQP", bounds=bounds,
        constraints=constraints,
        options={"maxiter": 6000, "ftol": 1e-12, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"Dual solver failed (C={C}): {result.message}")
    alpha = np.clip(result.x, 0.0, None if C is None else C)
    w = np.sum((alpha * t)[:, None] * X, axis=0)
    is_sv = alpha > 1e-5
    if C is None:
        free = is_sv
    else:
        free = (alpha > 1e-5) & (alpha < C - 1e-5)
    if np.any(free):
        b = float(np.mean(t[free] - X[free] @ w))
    else:
        # KKT bound fallback; the corresponding sklearn intercept is used only as a reference if needed.
        b = float(np.median(t[is_sv] - X[is_sv] @ w)) if np.any(is_sv) else 0.0
    dual_obj = -objective(alpha)
    return {
        "alpha": alpha, "w": w, "b": b, "support_mask": is_sv,
        "free_support_mask": free, "dual_objective": float(dual_obj),
        "equality_residual": float(abs(t @ alpha)),
        "success": bool(result.success), "solver_message": str(result.message),
    }


def solve_primal_soft(X: np.ndarray, t: np.ndarray, C: float) -> dict[str, Any]:
    """Solve min 1/2||w||^2 + C sum(zeta), with zeta_i >= 0."""
    m, n = X.shape
    # Variables are [w_1, ..., w_n, b, zeta_1, ..., zeta_m].
    w0 = np.zeros(n)
    b0 = 0.0
    margins0 = t * (X @ w0 + b0)
    z0 = np.maximum(1.0 - margins0, 0.0) + 0.1
    x0 = np.r_[w0, b0, z0]

    def objective(theta):
        w = theta[:n]
        zeta = theta[n + 1:]
        return 0.5 * float(w @ w) + C * float(np.sum(zeta))

    def objective_jac(theta):
        grad = np.zeros(n + 1 + m)
        grad[:n] = theta[:n]
        grad[n + 1:] = C
        return grad

    A = np.column_stack([X, np.ones(m)])

    def margin_constraints(theta):
        w, b, zeta = theta[:n], theta[n], theta[n + 1:]
        return t * (X @ w + b) + zeta - 1.0

    def margin_jac(theta):
        return np.column_stack([t[:, None] * X, t, np.eye(m)])

    bounds = [(None, None)] * (n + 1) + [(0.0, None)] * m
    result = minimize(
        objective, x0, jac=objective_jac, method="SLSQP", bounds=bounds,
        constraints=[{"type": "ineq", "fun": margin_constraints, "jac": margin_jac}],
        options={"maxiter": 6000, "ftol": 1e-11, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"Soft-margin primal solver failed (C={C}): {result.message}")
    return {"w": result.x[:n], "b": float(result.x[n]),
            "zeta": result.x[n + 1:], "objective": float(result.fun),
            "min_constraint": float(np.min(margin_constraints(result.x))),
            "success": bool(result.success)}


def sklearn_reference(X: np.ndarray, y: np.ndarray, C: float):
    model = SVC(kernel="linear", C=C, tol=1e-10, shrinking=False)
    model.fit(X, y)
    alpha = np.zeros(len(y), dtype=float)
    alpha[model.support_] = np.abs(model.dual_coef_[0])
    return {
        "model": model,
        "w": model.coef_[0].copy(),
        "b": float(model.intercept_[0]),
        "alpha": alpha,
        "support_mask": np.isin(np.arange(len(y)), model.support_),
        "accuracy": float(model.score(X, y)),
    }


def hinge_losses(margins: np.ndarray):
    hinge = np.maximum(0.0, 1.0 - margins)
    return hinge, hinge ** 2


def plot_dataset_and_margin(X, y, model, filename, title):
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=34, label="Class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=34, label="Class 1")
    w, b = model["w"], model["b"]
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 0.7, X[:, 0].max() + 0.7, 250),
                         np.linspace(X[:, 1].min() - 0.7, X[:, 1].max() + 0.7, 250))
    zz = w[0] * xx + w[1] * yy + b
    ax.contour(xx, yy, zz, levels=[-1, 0, 1], linestyles=["--", "-", "--"], linewidths=[1.2, 2.2, 1.2])
    mask = model.get("support_mask")
    if mask is not None and np.any(mask):
        ax.scatter(X[mask, 0], X[mask, 1], s=150, facecolors="none", edgecolors="black", linewidths=1.2, label="Support vectors")
    ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_alpha(alpha, y, filename):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    idx = np.arange(len(alpha))
    markerline, stemlines, baseline = ax.stem(idx, alpha, basefmt=" ")
    ax.set(title="Dual variables α: nonzero values identify support vectors",
           xlabel="Training sample index", ylabel="αᵢ")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_hinge_losses(filename):
    margins = np.linspace(-1.5, 2.5, 500)
    hinge, squared = hinge_losses(margins)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.plot(margins, hinge, label="Hinge loss: max(0, 1 − margin)", linewidth=2)
    ax.plot(margins, squared, label="Squared hinge loss", linewidth=2)
    ax.axvline(1, linestyle="--", linewidth=1, alpha=0.7)
    ax.set(title="Hinge loss vs. squared hinge loss", xlabel="Signed functional margin: t · f(x)", ylabel="Loss")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_soft_c(X, y, solutions, filename):
    fig, axes = plt.subplots(1, len(solutions), figsize=(4.8 * len(solutions), 4.5), sharex=True, sharey=True)
    if len(solutions) == 1:
        axes = [axes]
    for ax, (C, model) in zip(axes, solutions.items()):
        w, b = model["w"], model["b"]
        xlim = (X[:, 0].min() - 0.7, X[:, 0].max() + 0.7)
        ylim = (X[:, 1].min() - 0.7, X[:, 1].max() + 0.7)
        xx, yy = np.meshgrid(np.linspace(*xlim, 180), np.linspace(*ylim, 180))
        zz = w[0] * xx + w[1] * yy + b
        ax.contourf(xx, yy, zz >= 0, levels=[-0.5, 0.5, 1.5], alpha=0.12)
        ax.contour(xx, yy, zz, levels=[-1, 0, 1], linestyles=["--", "-", "--"], linewidths=[1, 2, 1])
        ax.scatter(X[y == 0, 0], X[y == 0, 1], s=24)
        ax.scatter(X[y == 1, 0], X[y == 1, 1], s=24)
        mask = model["support_mask"]
        ax.scatter(X[mask, 0], X[mask, 1], s=100, facecolors="none", edgecolors="black", linewidths=1)
        ax.set_title(f"C={C:g} · SV={int(mask.sum())}")
        ax.set_xlabel("Feature 1")
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("Feature 2")
    fig.suptitle("Soft-margin linear SVM: changing C")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=170, bbox_inches="tight")
    plt.close(fig)


def build_interactive_payload(Xh, yh, hard_dual, Xs, ys, soft_models):
    payload = {
        "hard": {
            "X": np.round(Xh, 6).tolist(), "y": yh.astype(int).tolist(),
            "alpha": np.round(hard_dual["alpha"], 8).tolist(),
            "w": np.round(hard_dual["w"], 8).tolist(), "b": round(hard_dual["b"], 8),
            "support": hard_dual["support_mask"].astype(int).tolist(),
        },
        "soft": {
            "X": np.round(Xs, 6).tolist(), "y": ys.astype(int).tolist(), "models": {},
        },
    }
    for C, model in soft_models.items():
        payload["soft"]["models"][str(C)] = {
            "C": C, "w": np.round(model["w"], 8).tolist(), "b": round(model["b"], 8),
            "alpha": np.round(model["alpha"], 8).tolist(),
            "support": model["support_mask"].astype(int).tolist(),
            "free_support": model["free_support_mask"].astype(int).tolist(),
            "primal_objective": round(float(model["primal"]["objective"]), 10),
            "dual_objective": round(float(model["dual_objective"]), 10),
            "objective_gap": round(float(abs(model["primal"]["objective"] - model["dual_objective"])), 12),
            "train_accuracy": round(float(model["sklearn"]["accuracy"]), 4),
        }
    return payload


def main():
    Xh, yh, th = make_separable_data()
    primal_hard = solve_primal_hard(Xh, th)
    dual_hard = solve_dual(Xh, th, C=None)
    hard_sklearn = sklearn_reference(Xh, yh, C=1e4)

    print("Lesson 5.5 — Under the Hood of Linear SVM Classifiers")
    print(f"Hard-margin data: X={Xh.shape}; class counts={np.bincount(yh).tolist()}")
    print("\nHard-margin primal vs dual")
    print(f"Primal objective: {primal_hard['objective']:.8f}")
    print(f"Dual objective:   {dual_hard['dual_objective']:.8f}")
    print(f"||w_primal - w_dual||: {np.linalg.norm(primal_hard['w'] - dual_hard['w']):.3e}")
    print(f"|b_primal - b_dual|:   {abs(primal_hard['b'] - dual_hard['b']):.3e}")
    print(f"Dual equality residual |t^T alpha|: {dual_hard['equality_residual']:.3e}")
    print(f"Support vectors: {int(dual_hard['support_mask'].sum())}/{len(Xh)}")

    Xs, ys, ts = make_noisy_data()
    soft_solutions = {}
    rows = []
    print("\nSoft-margin primal/dual cross-checks")
    for C in C_VALUES:
        primal = solve_primal_soft(Xs, ts, C)
        dual = solve_dual(Xs, ts, C=C)
        ref = sklearn_reference(Xs, ys, C=C)
        soft_solutions[C] = {**dual, "primal": primal, "sklearn": ref,
                             "support_mask": dual["support_mask"]}
        w_diff = float(np.linalg.norm(dual["w"] - ref["w"]))
        b_diff = float(abs(dual["b"] - ref["b"]))
        p_d_obj_diff = float(abs(primal["objective"] - dual["dual_objective"]))
        rows.append({
            "C": C,
            "primal_objective": primal["objective"],
            "dual_objective": dual["dual_objective"],
            "primal_dual_objective_abs_diff": p_d_obj_diff,
            "w_diff_vs_sklearn": w_diff,
            "b_diff_vs_sklearn": b_diff,
            "support_vectors": int(dual["support_mask"].sum()),
            "train_accuracy": ref["accuracy"],
        })
        print(f"C={C:<4g} | primal-dual obj diff={p_d_obj_diff:.2e} | "
              f"w diff vs sklearn={w_diff:.2e} | b diff={b_diff:.2e} | "
              f"SV={int(dual['support_mask'].sum())} | acc={ref['accuracy']:.3f}")

    # Hinge vs squared hinge using the same signed-margin input.
    example_margins = np.array([-1.0, 0.0, 0.5, 1.0, 1.5, 2.0])
    hinge, squared = hinge_losses(example_margins)
    hinge_rows = [{"signed_margin": float(m), "hinge_loss": float(h), "squared_hinge_loss": float(sh)}
                  for m, h, sh in zip(example_margins, hinge, squared)]

    plot_dataset_and_margin(Xh, yh, {**dual_hard, "support_mask": dual_hard["support_mask"]},
                            "01_hard_margin_primal_dual.png", "Hard-margin SVM: decision boundary and support vectors")
    plot_alpha(dual_hard["alpha"], yh, "02_hard_margin_dual_alphas.png")
    plot_hinge_losses("03_hinge_vs_squared_hinge.png")
    plot_soft_c(Xs, ys, soft_solutions, "04_soft_margin_C_comparison.png")

    metrics_path = OUT / "lesson_5_5_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    payload = build_interactive_payload(Xh, yh, dual_hard, Xs, ys, soft_solutions)
    payload["hard"]["primal_objective"] = round(float(primal_hard["objective"]), 10)
    payload["hard"]["dual_objective"] = round(float(dual_hard["dual_objective"]), 10)
    payload["hard"]["w_primal_dual_diff"] = float(np.linalg.norm(primal_hard["w"] - dual_hard["w"]))
    payload["hard"]["b_primal_dual_diff"] = float(abs(primal_hard["b"] - dual_hard["b"]))
    (HERE / "lesson_5_5_solutions.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    (OUT / "hinge_loss_examples.csv").write_text(
        "signed_margin,hinge_loss,squared_hinge_loss\n" + "\n".join(
            f"{r['signed_margin']},{r['hinge_loss']},{r['squared_hinge_loss']}" for r in hinge_rows
        ) + "\n", encoding="utf-8")

    print(f"\nSaved metrics: {metrics_path}")
    print("Saved interactive parameters: lesson_5_5_solutions.json")
    print("Saved plots:")
    for path in sorted(OUT.glob("*.png")):
        print(f"  - {path.name}")


if __name__ == "__main__":
    main()
