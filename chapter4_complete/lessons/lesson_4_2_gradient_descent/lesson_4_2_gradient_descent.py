# %% [markdown]
# # Lesson 4.2 — Gradient Descent
#
# **English:** Gradient Descent iteratively updates model parameters in the direction that reduces the cost.
# **Tiếng Việt:** Gradient Descent cập nhật tham số từng bước theo hướng làm giảm hàm mất mát.
#
# This lab compares Batch GD, Stochastic GD, and Mini-batch GD on the same synthetic linear-regression dataset.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "lesson_4_2"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(42)
m = 200
X = 2 * rng.rand(m, 1)
y = 4 + 3 * X + rng.randn(m, 1)
X_b = np.c_[np.ones((m, 1)), X]

def mse(theta):
    return float(np.mean((X_b @ theta - y) ** 2))

# %% [markdown]
# ## 1. Batch Gradient Descent
#
# Every update uses the entire training set.
# Each epoch computes the full gradient: `2/m * X.T @ (X @ theta - y)`.
# %%
eta = 0.1
n_epochs = 200
theta_batch = np.random.RandomState(42).randn(2, 1)
batch_losses = []
for epoch in range(n_epochs):
    gradients = (2 / m) * X_b.T @ (X_b @ theta_batch - y)
    theta_batch -= eta * gradients
    batch_losses.append(mse(theta_batch))

# %% [markdown]
# ## 2. Stochastic Gradient Descent
#
# Update from one randomly selected sample at a time. A decreasing learning-rate schedule helps the parameters settle.
# %%
t0, t1 = 5, 50
def learning_schedule(t):
    return t0 / (t + t1)

theta_sgd = np.random.RandomState(42).randn(2, 1)
sgd_losses = []
optimizer_rng = np.random.RandomState(42)
t = 0
for epoch in range(50):
    for _ in range(m):
        i = optimizer_rng.randint(m)
        xi = X_b[i:i+1]
        yi = y[i:i+1]
        gradients = 2 * xi.T @ (xi @ theta_sgd - yi)  # one sample: no division by m
        theta_sgd -= learning_schedule(t) * gradients
        t += 1
    sgd_losses.append(mse(theta_sgd))

# %% [markdown]
# ## 3. Mini-batch Gradient Descent
#
# Each update uses a small batch. This offers vectorized matrix operations while keeping updates more frequent than Batch GD.
# %%
theta_mini = np.random.RandomState(42).randn(2, 1)
mini_losses = []
batch_size = 20
n_epochs_mini = 100
for epoch in range(n_epochs_mini):
    indices = optimizer_rng.permutation(m)
    for start in range(0, m, batch_size):
        batch_idx = indices[start:start+batch_size]
        X_batch, y_batch = X_b[batch_idx], y[batch_idx]
        gradients = (2 / len(batch_idx)) * X_batch.T @ (X_batch @ theta_mini - y_batch)
        # A simple decaying learning rate
        eta_t = 0.05 / (1 + 0.02 * epoch)
        theta_mini -= eta_t * gradients
    mini_losses.append(mse(theta_mini))

# %% [markdown]
# ## 4. Compare the solutions
#
# All three methods should approach the least-squares optimum, but their paths and noise differ.
# %%
X_aug = X_b
theta_lstsq = np.linalg.lstsq(X_aug, y, rcond=None)[0]
rows = []
for name, theta in [
    ("Batch GD", theta_batch), ("Stochastic GD", theta_sgd),
    ("Mini-batch GD", theta_mini), ("Least Squares reference", theta_lstsq)
]:
    rows.append({"method": name, "intercept": float(theta[0,0]), "weight": float(theta[1,0]), "mse": float(np.mean((X_aug @ theta-y)**2))})
metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "gradient_descent_comparison.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(np.arange(1, len(batch_losses)+1), batch_losses, label="Batch GD")
ax.plot(np.arange(1, len(sgd_losses)+1), sgd_losses, label="Stochastic GD (epoch MSE)")
ax.plot(np.arange(1, len(mini_losses)+1), mini_losses, label="Mini-batch GD")
ax.axhline(float(np.mean((X_aug @ theta_lstsq-y)**2)), color="black", ls="--", label="Least-squares MSE")
ax.set(xlabel="Epoch", ylabel="Training MSE", title="Gradient Descent variants")
ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "01_gd_loss_curves.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(X[:,0], y[:,0], s=18, alpha=.6, label="Samples")
x_line = np.linspace(0, 2, 200)
for name, theta in [("Batch GD", theta_batch), ("SGD", theta_sgd), ("Mini-batch GD", theta_mini), ("Least squares", theta_lstsq)]:
    ax.plot(x_line, theta[0,0] + theta[1,0]*x_line, label=name)
ax.set(xlabel="x", ylabel="y", title="Learned regression lines"); ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "02_gd_fitted_lines.png", dpi=160); plt.close(fig)

summary = {"samples": m, "features": 1, "batch_size": batch_size, "results": rows}
(OUT / "gradient_descent_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(metrics.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
print(f"Outputs: {OUT}")
