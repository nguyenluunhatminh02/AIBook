"""Chapter 7 - Lesson 8: Gradient Boosting / Gradient Tree Boosting.

Recreates the book's noisy quadratic regression example, first manually fitting
three trees to successive residuals, then using Scikit-Learn's
GradientBoostingRegressor. It also demonstrates shrinkage and early stopping.
"""

from __future__ import annotations

from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor

OUTPUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42


def make_quadratic_data(seed: int, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate y = 3x^2 + Gaussian noise, following the book's example."""
    rng = np.random.RandomState(seed)
    X = rng.rand(n_samples, 1) - 0.5
    y = 3 * X[:, 0] ** 2 + 0.05 * rng.randn(n_samples)
    return X, y


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    # The book's 100-sample noisy quadratic training dataset.
    X_train, y_train = make_quadratic_data(seed=42, n_samples=100)
    # Separate validation and test sets from the same generating process.
    X_validation, y_validation = make_quadratic_data(seed=2026, n_samples=500)
    X_test, y_test = make_quadratic_data(seed=2027, n_samples=500)

    # ------------------------------------------------------------------
    # 1) Manual Gradient Tree Boosting: each tree fits the previous residuals.
    # ------------------------------------------------------------------
    manual_trees: list[DecisionTreeRegressor] = []
    residual = y_train.copy()
    manual_predictions = []
    ensemble_train_predictions = np.zeros_like(y_train)

    for stage, tree_seed in enumerate((42, 43, 44), start=1):
        tree = DecisionTreeRegressor(max_depth=2, random_state=tree_seed)
        tree.fit(X_train, residual)
        manual_trees.append(tree)
        tree_prediction = tree.predict(X_train)
        ensemble_train_predictions += tree_prediction
        manual_predictions.append(ensemble_train_predictions.copy())
        residual = residual - tree_prediction
        print(
            f"Manual stage {stage}: residual RMSE="
            f"{float(np.sqrt(np.mean(residual ** 2))):.5f}"
        )

    X_new = np.array([[-0.4], [0.0], [0.5]])
    manual_new_predictions = sum(tree.predict(X_new) for tree in manual_trees)
    print("\nManual 3-tree predictions for X_new:")
    print(np.array2string(manual_new_predictions, precision=8))

    # ------------------------------------------------------------------
    # 2) Scikit-Learn equivalent: three trees, learning_rate=1.0.
    # ------------------------------------------------------------------
    gbrt_3 = GradientBoostingRegressor(
        max_depth=2,
        n_estimators=3,
        learning_rate=1.0,
        random_state=42,
    )
    gbrt_3.fit(X_train, y_train)

    # A larger ensemble using shrinkage.
    gbrt_shrinkage = GradientBoostingRegressor(
        max_depth=2,
        n_estimators=100,
        learning_rate=0.1,
        random_state=42,
    )

    # Book's early-stopping setup: small learning rate, high estimator cap,
    # and patience of 10 rounds without useful validation improvement.
    gbrt_early = GradientBoostingRegressor(
        max_depth=2,
        learning_rate=0.05,
        n_estimators=500,
        n_iter_no_change=10,
        random_state=42,
    )

    models = [
        ("Single Decision Tree", DecisionTreeRegressor(max_depth=2, random_state=42)),
        ("GBRT: 3 trees, lr=1.0", gbrt_3),
        ("GBRT: 100 trees, lr=0.1", gbrt_shrinkage),
        ("GBRT: early stopping", gbrt_early),
    ]

    print("\nModel comparison on an independent test set:")
    print(f"{'Model':30s} {'Trees':>7s} {'Train RMSE':>12s} {'Test RMSE':>11s} {'Fit (s)':>9s}")
    fitted_models: dict[str, object] = {}
    for name, model in models:
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        train_rmse = rmse(y_train, model.predict(X_train))
        test_rmse = rmse(y_test, model.predict(X_test))
        tree_count = getattr(model, "n_estimators_", 1)
        fitted_models[name] = model
        print(
            f"{name:30s} {tree_count:7d} {train_rmse:12.5f} "
            f"{test_rmse:11.5f} {fit_seconds:9.4f}"
        )

    print(f"\nEarly-stopping model actually used {gbrt_early.n_estimators_} trees.")

    # ------------------------------------------------------------------
    # 3) Plot curves and stage-wise error.
    # ------------------------------------------------------------------
    x_grid = np.linspace(-0.5, 0.5, 500).reshape(-1, 1)
    y_true_grid = 3 * x_grid[:, 0] ** 2

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    axes[0].scatter(X_train[:, 0], y_train, s=22, alpha=0.65, label="Training samples")
    axes[0].plot(x_grid[:, 0], y_true_grid, linestyle="--", label="Noise-free target")
    axes[0].plot(
        x_grid[:, 0], fitted_models["Single Decision Tree"].predict(x_grid),
        label="One decision tree"
    )
    axes[0].plot(
        x_grid[:, 0], gbrt_3.predict(x_grid),
        label="3-tree GBRT (learning_rate=1.0)"
    )
    axes[0].plot(
        x_grid[:, 0], gbrt_shrinkage.predict(x_grid),
        label="100-tree GBRT (learning_rate=0.1)"
    )
    axes[0].set_title("Gradient Tree Boosting fits")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("y")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        np.arange(1, len(manual_predictions) + 1),
        [float(np.sqrt(np.mean((y_train - pred) ** 2))) for pred in manual_predictions],
        marker="o", label="Manual residual-fitting (train)"
    )
    axes[1].set_title("Manual boosting: residual error by stage")
    axes[1].set_xlabel("Number of trees")
    axes[1].set_ylabel("Training RMSE")
    axes[1].set_xticks([1, 2, 3])
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fit_plot = OUTPUT_DIR / "lesson_7_8_gradient_boosting_fits.png"
    fig.savefig(fit_plot, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Stage-wise RMSE on validation data (keep the test set untouched for final evaluation).
    train_stage_rmse = [rmse(y_train, pred) for pred in gbrt_shrinkage.staged_predict(X_train)]
    validation_stage_rmse = [rmse(y_validation, pred) for pred in gbrt_shrinkage.staged_predict(X_validation)]
    stages = np.arange(1, len(train_stage_rmse) + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(stages, train_stage_rmse, label="Train RMSE")
    ax.plot(stages, validation_stage_rmse, label="Validation RMSE")
    best_stage = int(np.argmin(validation_stage_rmse) + 1)
    ax.axvline(best_stage, linestyle="--", label=f"Lowest validation RMSE: stage {best_stage}")
    ax.set_title("Gradient Boosting: error as trees are added")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("RMSE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    stage_plot = OUTPUT_DIR / "lesson_7_8_gradient_boosting_staged_rmse.png"
    fig.savefig(stage_plot, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("\nGenerated files:")
    print(f"- {fit_plot}")
    print(f"- {stage_plot}")
    print(f"\nLowest validation RMSE for 100-tree shrinkage model: "
          f"{min(validation_stage_rmse):.5f} at stage {best_stage}")
    print(f"Test RMSE of the fixed 100-tree model: "
          f"{rmse(y_test, gbrt_shrinkage.predict(X_test)):.5f}")


if __name__ == "__main__":
    main()
