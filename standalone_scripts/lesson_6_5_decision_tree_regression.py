"""Chapter 6 - Lesson 5: Decision Tree Regression

Reproduces the noisy quadratic example from Hands-On Machine Learning,
3rd edition, Chapter 6 (Decision Trees), then compares tree complexity and
regularization using min_samples_leaf=10.

Run:
    pip install numpy matplotlib scikit-learn
    python lesson_6_5_decision_tree_regression.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text


def make_quadratic_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Create the same noisy quadratic dataset used in the book."""
    np.random.seed(42)
    X = np.random.rand(200, 1) - 0.5
    y = X**2 + 0.025 * np.random.randn(200, 1)
    return X, y.ravel()


def plot_regression_predictions(
    X: np.ndarray,
    y: np.ndarray,
    models: list[tuple[str, DecisionTreeRegressor]],
    filename: str,
) -> None:
    """Plot observed data and each model's piecewise-constant predictions."""
    x_grid = np.linspace(-0.5, 0.5, 500).reshape(-1, 1)
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), sharey=True)

    if len(models) == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models):
        y_pred = model.predict(x_grid)
        ax.scatter(X[:, 0], y, s=18, alpha=0.65, label="Training samples")
        ax.plot(x_grid[:, 0], y_pred, color="red", linewidth=2.5, label="Tree prediction")
        ax.set_title(name)
        ax.set_xlabel("x₁")
        ax.set_ylabel("Predicted y")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle("Decision Tree Regression: Piecewise-constant predictions")
    fig.tight_layout()
    fig.savefig(filename, dpi=160, bbox_inches="tight")
    print(f"\nSaved plot: {filename}")
    plt.show()


def main() -> None:
    X, y = make_quadratic_dataset()

    print("CHAPTER 6 — LESSON 5: DECISION TREE REGRESSION")
    print("=" * 56)
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print("Target formula: y = x^2 + Gaussian noise")
    print("\nFirst five rows:")
    for x_value, y_value in zip(X[:5, 0], y[:5]):
        print(f"x={x_value:+.4f}  y={y_value:+.4f}")

    # Model A: reproduce the book's max_depth=2 example.
    tree_depth_2 = DecisionTreeRegressor(max_depth=2, random_state=42)
    tree_depth_2.fit(X, y)

    # Model B: a deeper tree; compare its more detailed regions.
    tree_depth_3 = DecisionTreeRegressor(max_depth=3, random_state=42)
    tree_depth_3.fit(X, y)

    print("\nEXPERIMENT 1 — max_depth")
    print("-" * 56)
    for name, model in [("max_depth=2", tree_depth_2), ("max_depth=3", tree_depth_3)]:
        train_mse = mean_squared_error(y, model.predict(X))
        print(
            f"{name:14s} depth={model.get_depth()}  "
            f"leaves={model.get_n_leaves():2d}  train_MSE={train_mse:.6f}"
        )

    print("\nDecision rules for max_depth=2:")
    print(export_text(tree_depth_2, feature_names=["x1"]))

    # Visualize the regression tree structure (book's Figure 6-4 style).
    plt.figure(figsize=(14, 7))
    plot_tree(
        tree_depth_2,
        feature_names=["x1"],
        filled=True,
        rounded=True,
        precision=3,
    )
    plt.title("DecisionTreeRegressor (max_depth=2)")
    plt.tight_layout()
    plt.savefig("lesson_6_5_tree_structure.png", dpi=160, bbox_inches="tight")
    print("Saved plot: lesson_6_5_tree_structure.png")
    plt.show()

    # Experiment 2: compare an unconstrained tree with the book's
    # regularized model (min_samples_leaf=10).
    tree_unrestricted = DecisionTreeRegressor(random_state=42)
    tree_regularized = DecisionTreeRegressor(
        min_samples_leaf=10,
        random_state=42,
    )
    tree_unrestricted.fit(X, y)
    tree_regularized.fit(X, y)

    print("\nEXPERIMENT 2 — Regularization with min_samples_leaf")
    print("-" * 56)
    print(f"{'Model':24s} {'Depth':>7s} {'Leaves':>8s} {'Train MSE':>12s}")
    for name, model in [
        ("No restrictions", tree_unrestricted),
        ("min_samples_leaf=10", tree_regularized),
    ]:
        train_mse = mean_squared_error(y, model.predict(X))
        print(
            f"{name:24s} {model.get_depth():7d} "
            f"{model.get_n_leaves():8d} {train_mse:12.6f}"
        )

    plot_regression_predictions(
        X,
        y,
        [
            ("No restrictions (can overfit)", tree_unrestricted),
            ("Regularized: min_samples_leaf=10", tree_regularized),
        ],
        "lesson_6_5_regularization_comparison.png",
    )

    # Demonstrate the predicted value in a leaf: it is the average target
    # value of the training samples that reach that leaf.
    sample = np.array([[0.2]])
    prediction = tree_depth_2.predict(sample)[0]
    print("\nSINGLE PREDICTION")
    print(f"Input x1={sample[0, 0]:.3f} -> predicted y={prediction:.6f}")
    print("The prediction is the mean target value of training samples in that leaf.")

    print("\nDone. Compare the generated plots and experiment with the parameters.")


if __name__ == "__main__":
    main()
