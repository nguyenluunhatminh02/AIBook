"""Chapter 7 - Lesson 9: Histogram-Based Gradient Boosting (HGB)

Run:
    python lesson_7_9_hist_gradient_boosting.py

The script compares classic Gradient Boosting with Histogram-Based Gradient
Boosting on a synthetic regression dataset, then demonstrates HGB's support
for categorical integer features and missing numerical values.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


OUTPUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return root mean squared error, compatible with recent sklearn versions."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_regression_benchmark():
    """Create a reproducible nonlinear regression problem."""
    X, y = make_friedman1(
        n_samples=20_000,
        n_features=10,
        noise=1.0,
        random_state=RANDOM_STATE,
    )
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )


def benchmark_models(X_train, X_test, y_train, y_test):
    """Compare classical GBRT and HGB with the same boosting-round budget."""
    models = {
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.1,
            max_leaf_nodes=15,
            max_bins=255,
            early_stopping=False,
            random_state=RANDOM_STATE,
        ),
    }

    results = {}
    predictions = {}
    print("\n[1] Classic GBRT vs Histogram-Based GBRT")
    print(f"Training samples: {len(X_train):,} | Test samples: {len(X_test):,}")
    print(f"Features: {X_train.shape[1]}")
    print("\nModel                              Fit seconds   Test RMSE   Test R2")
    print("-" * 72)

    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        y_pred = model.predict(X_test)
        test_rmse = rmse(y_test, y_pred)
        test_r2 = float(r2_score(y_test, y_pred))
        results[name] = {
            "fit_seconds": fit_seconds,
            "test_rmse": test_rmse,
            "test_r2": test_r2,
        }
        predictions[name] = y_pred
        print(f"{name:34s} {fit_seconds:10.4f} {test_rmse:11.4f} {test_r2:9.4f}")

    return results, predictions


def demonstrate_binning():
    """Show a simple one-feature illustration of quantile binning."""
    rng = np.random.default_rng(RANDOM_STATE)
    feature = rng.normal(loc=0.0, scale=1.0, size=1_000)
    n_bins = 8
    edges = np.quantile(feature, np.linspace(0, 1, n_bins + 1))
    # Keep the end points open-ended for np.digitize and avoid duplicate edges.
    internal_edges = np.unique(edges[1:-1])
    bin_ids = np.digitize(feature, internal_edges, right=False)

    print("\n[2] A tiny illustration of feature binning")
    print(f"Requested bins: {n_bins}")
    print(f"Actual non-empty bins: {len(np.unique(bin_ids))}")
    print(f"Raw feature values: {feature[:8].round(3).tolist()}")
    print(f"Integer bin IDs:    {bin_ids[:8].tolist()}")
    print("HGB internally performs histogram binning; this NumPy example is for intuition.")


def demonstrate_missing_and_categorical():
    """Demonstrate HGB's native missing-value and categorical-feature support."""
    rng = np.random.default_rng(RANDOM_STATE)
    n_samples = 2_000

    # Column 0 is a categorical integer feature with four categories.
    category = rng.integers(0, 4, size=n_samples).astype(float)
    x1 = rng.normal(size=n_samples)
    x2 = rng.uniform(-2, 2, size=n_samples)

    category_effect = np.choose(category.astype(int), [-1.5, -0.4, 0.6, 1.7])
    y = 2.2 * x1 - 0.8 * x2 + category_effect + rng.normal(0, 0.25, n_samples)

    X = np.column_stack([category, x1, x2])

    # Inject missing values into numerical columns; HGB can learn missing-value routing.
    missing_mask = rng.random((n_samples, 2)) < 0.08
    X[:, 1:] = np.where(missing_mask, np.nan, X[:, 1:])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = HistGradientBoostingRegressor(
        categorical_features=[0],
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=15,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\n[3] Native categorical + missing-value support")
    print("Feature 0: categorical integer values {0, 1, 2, 3}")
    print("Features 1 and 2: continuous values, with some NaNs")
    print(f"Test RMSE: {rmse(y_test, pred):.4f}")
    print("Fit completed without a separate imputer for the numerical NaNs.")


def create_plots(y_test, predictions, results):
    """Save a prediction plot and a benchmark comparison plot."""
    # Prediction comparison: show a reproducible subset for readability.
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(y_test), size=min(450, len(y_test)), replace=False)
    order = np.argsort(y_test[sample_idx])
    idx = sample_idx[order]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (name, y_pred) in zip(axes, predictions.items()):
        ax.scatter(y_test[idx], y_pred[idx], alpha=0.55, s=18)
        low = min(float(y_test[idx].min()), float(y_pred[idx].min()))
        high = max(float(y_test[idx].max()), float(y_pred[idx].max()))
        ax.plot([low, high], [low, high], linestyle="--")
        ax.set_title(name.replace("Regressor", ""))
        ax.set_xlabel("Actual target")
        ax.set_ylabel("Predicted target")
        ax.grid(True, alpha=0.25)
    fig.suptitle("Gradient Boosting: actual vs predicted")
    fig.tight_layout()
    prediction_path = OUTPUT_DIR / "lesson_7_9_hgb_predictions.png"
    fig.savefig(prediction_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    names = list(results.keys())
    fit_times = [results[name]["fit_seconds"] for name in names]
    test_rmses = [results[name]["test_rmse"] for name in names]

    axes[0].bar(["Classic GBRT", "Histogram HGB"], fit_times)
    axes[0].set_title("Fit time (seconds)")
    axes[0].set_ylabel("Seconds")
    axes[0].tick_params(axis="x", rotation=10)

    axes[1].bar(["Classic GBRT", "Histogram HGB"], test_rmses)
    axes[1].set_title("Test RMSE (lower is better)")
    axes[1].set_ylabel("RMSE")
    axes[1].tick_params(axis="x", rotation=10)
    fig.suptitle("Classic GBRT vs Histogram-Based GBRT")
    fig.tight_layout()
    benchmark_path = OUTPUT_DIR / "lesson_7_9_hgb_benchmark.png"
    fig.savefig(benchmark_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("\n[4] Saved plots")
    print(f"- {prediction_path}")
    print(f"- {benchmark_path}")


def main():
    print("=" * 72)
    print("CHAPTER 7 - LESSON 9: HISTOGRAM-BASED GRADIENT BOOSTING")
    print("=" * 72)

    X_train, X_test, y_train, y_test = make_regression_benchmark()
    results, predictions = benchmark_models(X_train, X_test, y_train, y_test)
    demonstrate_binning()
    demonstrate_missing_and_categorical()
    create_plots(y_test, predictions, results)

    print("\nKey takeaways:")
    print("1. HGB bins continuous feature values into integer bins.")
    print("2. max_bins defaults to 255 and cannot exceed 255 in this API.")
    print("3. HGB supports missing values and categorical integer features.")
    print("4. Benchmark timing depends on dataset size, hardware, and library version.")


if __name__ == "__main__":
    main()
