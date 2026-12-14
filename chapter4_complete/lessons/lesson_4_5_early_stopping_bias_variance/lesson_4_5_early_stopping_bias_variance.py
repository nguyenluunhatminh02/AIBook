# %% [markdown]
# # Lesson 4.5 — Early Stopping & Bias–Variance Trade-off
#
# **English:** Early stopping keeps the model from continuing to fit noise after validation error stops improving.
# **Tiếng Việt:** Early stopping dừng quá trình học khi validation error không còn cải thiện, giúp hạn chế overfitting.
# %%
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "lesson_4_5"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(42)
m = 40
X = 6 * rng.rand(m, 1) - 3
y = 0.5 * X**2 + X + 2 + rng.randn(m, 1)
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=.30, random_state=42)

# %% [markdown]
# ## 1. Prepare a flexible polynomial feature space
#
# We use a high-degree polynomial model to make overfitting possible. Scaling is important for stable gradient-based optimization.
# %%
preprocess = make_pipeline(PolynomialFeatures(degree=90, include_bias=False), StandardScaler())
X_train_prep = preprocess.fit_transform(X_train)
X_valid_prep = preprocess.transform(X_valid)

# %% [markdown]
# ## 2. Train with partial_fit and retain the best validation checkpoint
#
# `partial_fit()` performs one incremental pass. We save the best model and stop after several epochs without improvement.
# %%
model = SGDRegressor(penalty=None, eta0=.0005, learning_rate="constant", max_iter=1, tol=None, random_state=42)
n_epochs = 500
patience = 30
best_valid_rmse = float("inf")
best_epoch = 0
best_model = None
wait = 0
history = []
for epoch in range(n_epochs):
    model.partial_fit(X_train_prep, y_train.ravel())
    train_rmse = mean_squared_error(y_train, model.predict(X_train_prep))**.5
    valid_rmse = mean_squared_error(y_valid, model.predict(X_valid_prep))**.5
    history.append({"epoch": epoch + 1, "train_rmse": float(train_rmse), "validation_rmse": float(valid_rmse)})
    if valid_rmse < best_valid_rmse - 1e-5:
        best_valid_rmse = float(valid_rmse)
        best_epoch = epoch + 1
        best_model = deepcopy(model)
        wait = 0
    else:
        wait += 1
    if wait >= patience:
        break

history_df = pd.DataFrame(history)
history_df.to_csv(OUT / "early_stopping_history.csv", index=False)

# %% [markdown]
# ## 3. Evaluate the best checkpoint
# %%
best_train_rmse = mean_squared_error(y_train, best_model.predict(X_train_prep))**.5
best_valid_rmse = mean_squared_error(y_valid, best_model.predict(X_valid_prep))**.5

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(history_df.epoch, history_df.train_rmse, label="Training RMSE")
ax.plot(history_df.epoch, history_df.validation_rmse, label="Validation RMSE")
ax.axvline(best_epoch, color="black", ls="--", label=f"Best epoch = {best_epoch}")
ax.set(xlabel="Epoch", ylabel="RMSE", title="Early stopping: restore the best validation checkpoint")
ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "01_early_stopping_curves.png", dpi=160); plt.close(fig)

summary = {"epochs_run": len(history_df), "best_epoch": best_epoch, "best_train_rmse": float(best_train_rmse), "best_validation_rmse": float(best_valid_rmse), "patience": patience}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(f"Outputs: {OUT}")
