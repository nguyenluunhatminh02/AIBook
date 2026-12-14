# %% [markdown]
# # Lesson 4.7 — Softmax Regression & NumPy Batch GD
#
# **English:** Softmax Regression generalizes Logistic Regression to mutually exclusive multiclass classification.
# **Tiếng Việt:** Softmax Regression mở rộng Logistic Regression cho bài toán nhiều lớp loại trừ lẫn nhau.
#
# This lab implements Batch Gradient Descent with validation-based early stopping using NumPy, then compares it with scikit-learn.
# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "lesson_4_7"
OUT.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. Load Iris and split train / validation / test
#
# We use petal length and petal width so the learned decision regions can be drawn in 2D.
# %%
iris = load_iris()
X = iris.data[:, 2:4]
y = iris.target
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=.20, random_state=42, stratify=y)
X_train, X_valid, y_train, y_valid = train_test_split(X_train_full, y_train_full, test_size=.25, random_state=42, stratify=y_train_full)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_valid_s = scaler.transform(X_valid)
X_test_s = scaler.transform(X_test)

# %% [markdown]
# ## 2. Stable softmax and cross-entropy functions
#
# Subtracting the row maximum before exponentiation improves numerical stability.
# %%
def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

def one_hot(y, n_classes):
    out = np.zeros((len(y), n_classes))
    out[np.arange(len(y)), y] = 1.0
    return out

def cross_entropy(X_b, y, theta):
    probs = softmax(X_b @ theta)
    eps = 1e-15
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], eps, 1.0))))

# %% [markdown]
# ## 3. Batch Gradient Descent with early stopping
#
# Gradient: `X.T @ (P - Y) / m`. The intercept column is not regularized.
# %%
n_classes = len(np.unique(y_train))
X_train_b = np.c_[np.ones((len(X_train_s), 1)), X_train_s]
X_valid_b = np.c_[np.ones((len(X_valid_s), 1)), X_valid_s]
X_test_b = np.c_[np.ones((len(X_test_s), 1)), X_test_s]
Y_train = one_hot(y_train, n_classes)
theta = np.zeros((X_train_b.shape[1], n_classes))
learning_rate = .15
l2 = .01
max_epochs = 3000
patience = 150
best_val_loss = float("inf")
best_theta = theta.copy()
best_epoch = 0
wait = 0
history = []
for epoch in range(1, max_epochs + 1):
    probabilities = softmax(X_train_b @ theta)
    gradients = X_train_b.T @ (probabilities - Y_train) / len(X_train_b)
    # L2 regularization excludes the bias row.
    gradients[1:] += (l2 / len(X_train_b)) * theta[1:]
    theta -= learning_rate * gradients
    train_loss = cross_entropy(X_train_b, y_train, theta)
    valid_loss = cross_entropy(X_valid_b, y_valid, theta)
    history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": valid_loss})
    if valid_loss < best_val_loss - 1e-8:
        best_val_loss = valid_loss
        best_theta = theta.copy()
        best_epoch = epoch
        wait = 0
    else:
        wait += 1
    if wait >= patience:
        break

# %% [markdown]
# ## 4. Evaluate on the untouched test set
# %%
best_probs = softmax(X_test_b @ best_theta)
y_pred = np.argmax(best_probs, axis=1)
numpy_accuracy = float(accuracy_score(y_test, y_pred))

# Scikit-learn's multinomial LogisticRegression performs Softmax Regression for multiclass Iris.
sk_model = LogisticRegression(C=30, max_iter=5000, random_state=42)
sk_model.fit(X_train_s, y_train)
sk_pred = sk_model.predict(X_test_s)
sk_accuracy = float(accuracy_score(y_test, sk_pred))

metrics = {
    "numpy_softmax_test_accuracy": numpy_accuracy,
    "sklearn_softmax_test_accuracy": sk_accuracy,
    "best_epoch": int(best_epoch),
    "epochs_run": len(history),
    "best_validation_cross_entropy": float(best_val_loss),
    "numpy_confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
}
(OUT / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
pd.DataFrame(history).to_csv(OUT / "softmax_training_history.csv", index=False)
pd.DataFrame([metrics | {"numpy_confusion_matrix": json.dumps(metrics["numpy_confusion_matrix"])}]).to_csv(OUT / "softmax_metrics.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.8))
hist_df = pd.DataFrame(history)
ax.plot(hist_df.epoch, hist_df.train_loss, label="Training cross-entropy")
ax.plot(hist_df.epoch, hist_df.validation_loss, label="Validation cross-entropy")
ax.axvline(best_epoch, color="black", ls="--", label=f"Best epoch={best_epoch}")
ax.set(xlabel="Epoch", ylabel="Cross-entropy", title="NumPy Softmax Regression with early stopping")
ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "01_softmax_learning_curves.png", dpi=160); plt.close(fig)

# Decision regions in the original petal-length / petal-width space.
x0_min, x0_max = X[:,0].min() - .5, X[:,0].max() + .5
x1_min, x1_max = X[:,1].min() - .5, X[:,1].max() + .5
xx0, xx1 = np.meshgrid(np.linspace(x0_min, x0_max, 250), np.linspace(x1_min, x1_max, 250))
grid = np.c_[xx0.ravel(), xx1.ravel()]
grid_s = scaler.transform(grid)
grid_b = np.c_[np.ones((len(grid_s), 1)), grid_s]
Z = np.argmax(softmax(grid_b @ best_theta), axis=1).reshape(xx0.shape)
fig, ax = plt.subplots(figsize=(8, 5.8))
ax.contourf(xx0, xx1, Z, alpha=.22, levels=np.arange(-.5, n_classes+.5, 1), cmap="viridis")
scatter = ax.scatter(X_train[:,0], X_train[:,1], c=y_train, cmap="viridis", edgecolors="k", s=34, label="Train")
ax.scatter(X_test[:,0], X_test[:,1], c=y_test, cmap="viridis", marker="x", s=45, label="Test")
ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)", title="NumPy Softmax decision regions — Iris")
ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "02_softmax_decision_regions.png", dpi=160); plt.close(fig)

print(json.dumps(metrics, indent=2))
print("Classification report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))
print(f"Outputs: {OUT}")
