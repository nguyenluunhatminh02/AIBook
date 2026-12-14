# %% [markdown]
# # Lesson 4.3 — Polynomial Regression & Learning Curves
#
# **English:** Polynomial features let a linear model fit nonlinear relationships.
# **Tiếng Việt:** Polynomial Regression thêm các lũy thừa của feature để mô hình tuyến tính có thể khớp quan hệ phi tuyến.
#
# We compare degrees 1, 2, and 10 on a noisy quadratic dataset, then inspect learning curves.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "lesson_4_3"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(42)
m = 100
X = 6 * rng.rand(m, 1) - 3
y = 0.5 * X**2 + X + 2 + rng.randn(m, 1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42)

# %% [markdown]
# ## 1. Fit polynomial models of different complexity
#
# Degree 1 may underfit; degree 2 matches the data-generating shape; a high degree may overfit noise.
# %%
models = {}
rows = []
for degree in [1, 2, 10]:
    model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), StandardScaler(), LinearRegression())
    model.fit(X_train, y_train.ravel())
    models[degree] = model
    train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
    test_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    rows.append({"degree": degree, "train_rmse": float(train_rmse), "test_rmse": float(test_rmse)})
metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "polynomial_degree_comparison.csv", index=False)

# %% [markdown]
# ## 2. Visualize fitted curves
# %%
x_plot = np.linspace(-3, 3, 400).reshape(-1, 1)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, degree in zip(axes, [1, 2, 10]):
    ax.scatter(X_train[:,0], y_train, s=18, alpha=.65, label="Train")
    ax.scatter(X_test[:,0], y_test, s=18, alpha=.45, marker="x", label="Test")
    ax.plot(x_plot[:,0], models[degree].predict(x_plot), color="crimson", lw=2, label=f"Degree {degree}")
    ax.set_title(f"Polynomial degree {degree}"); ax.set_xlabel("x"); ax.grid(alpha=.2)
axes[0].set_ylabel("y"); axes[-1].legend(); fig.tight_layout(); fig.savefig(OUT / "01_polynomial_fits.png", dpi=160); plt.close(fig)

# %% [markdown]
# ## 3. Learning curves
#
# Learning curves compare training and validation error as the training set grows. A persistent gap suggests high variance; both errors high suggests high bias.
# %%
learning_rows = []
fig, ax = plt.subplots(figsize=(8, 5))
for degree, color in [(1, "tab:blue"), (2, "tab:green"), (10, "tab:red")]:
    estimator = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), StandardScaler(), LinearRegression())
    sizes, train_scores, valid_scores = learning_curve(
        estimator, X, y.ravel(), train_sizes=np.linspace(.1, 1.0, 12), cv=5,
        scoring="neg_root_mean_squared_error", n_jobs=1
    )
    train_error = -train_scores.mean(axis=1)
    valid_error = -valid_scores.mean(axis=1)
    ax.plot(sizes, train_error, "--", color=color, alpha=.9, label=f"Degree {degree} train")
    ax.plot(sizes, valid_error, color=color, label=f"Degree {degree} validation")
    for size, tr, va in zip(sizes, train_error, valid_error):
        learning_rows.append({"degree": degree, "train_size": int(size), "train_rmse": float(tr), "validation_rmse": float(va)})
ax.set(xlabel="Training samples", ylabel="RMSE", title="Learning curves: polynomial degree")
ax.grid(alpha=.25); ax.legend(ncol=2, fontsize=8); fig.tight_layout(); fig.savefig(OUT / "02_learning_curves.png", dpi=160); plt.close(fig)
pd.DataFrame(learning_rows).to_csv(OUT / "learning_curves.csv", index=False)

(OUT / "summary.json").write_text(json.dumps({"degree_comparison": rows}, indent=2), encoding="utf-8")
print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"Outputs: {OUT}")
