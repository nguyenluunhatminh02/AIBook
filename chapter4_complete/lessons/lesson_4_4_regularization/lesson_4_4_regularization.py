# %% [markdown]
# # Lesson 4.4 — Regularized Linear Models: Ridge, Lasso, Elastic Net
#
# **English:** Regularization constrains model weights to reduce overfitting.
# **Tiếng Việt:** Regularization hạn chế độ lớn của trọng số để giảm nguy cơ overfitting.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "lesson_4_4"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(42)
m = 120
X = 6 * rng.rand(m, 1) - 3
y = 0.5 * X**2 + X + 2 + rng.randn(m, 1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42)

# %% [markdown]
# ## 1. Compare plain Linear Regression, Ridge, Lasso, and Elastic Net
#
# Ridge uses an L2 penalty; Lasso uses an L1 penalty and can set some coefficients to zero; Elastic Net mixes both.
# %%
degree = 10
configs = [
    ("Linear", LinearRegression()),
    ("Ridge alpha=0.1", Ridge(alpha=.1)),
    ("Ridge alpha=10", Ridge(alpha=10)),
    ("Lasso alpha=0.05", Lasso(alpha=.05, max_iter=100000)),
    ("ElasticNet alpha=0.05", ElasticNet(alpha=.05, l1_ratio=.5, max_iter=100000)),
]
rows = []
models = {}
for name, regressor in configs:
    model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False), StandardScaler(), regressor)
    model.fit(X_train, y_train.ravel())
    models[name] = model
    pred_train, pred_test = model.predict(X_train), model.predict(X_test)
    rows.append({"model": name, "train_rmse": float(mean_squared_error(y_train, pred_train)**.5), "test_rmse": float(mean_squared_error(y_test, pred_test)**.5)})
metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "regularization_comparison.csv", index=False)

# %% [markdown]
# ## 2. Plot fitted curves
# %%
x_plot = np.linspace(-3, 3, 400).reshape(-1, 1)
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.scatter(X_train[:,0], y_train, s=18, alpha=.55, label="Training samples")
for name, _ in configs:
    ax.plot(x_plot[:,0], models[name].predict(x_plot), lw=1.8, label=name)
ax.set(xlabel="x", ylabel="y", title="Degree-10 polynomial models with regularization")
ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2); fig.tight_layout(); fig.savefig(OUT / "01_regularized_fits.png", dpi=160); plt.close(fig)

# %% [markdown]
# ## 3. Compare coefficient magnitudes
#
# The intercept is not included in the penalty; this plot shows the transformed-feature coefficients.
# %%
coef_rows = []
for name, model in models.items():
    coefs = model[-1].coef_.ravel()
    for idx, value in enumerate(coefs, start=1):
        coef_rows.append({"model": name, "polynomial_feature_index": idx, "coefficient": float(value)})
coef_df = pd.DataFrame(coef_rows)
coef_df.to_csv(OUT / "regularization_coefficients.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 5))
for name in models:
    subset = coef_df[coef_df.model == name]
    ax.plot(subset.polynomial_feature_index, subset.coefficient, marker="o", ms=3, label=name)
ax.axhline(0, color="black", lw=.8); ax.set(xlabel="Polynomial feature index", ylabel="Coefficient", title="Regularization shrinks model coefficients")
ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "02_coefficient_comparison.png", dpi=160); plt.close(fig)

(OUT / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"Outputs: {OUT}")
