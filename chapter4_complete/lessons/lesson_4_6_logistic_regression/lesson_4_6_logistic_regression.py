# %% [markdown]
# # Lesson 4.6 — Logistic Regression
#
# **English:** Logistic Regression estimates the probability of a positive class using the sigmoid function.
# **Tiếng Việt:** Logistic Regression ước lượng xác suất thuộc lớp dương bằng hàm sigmoid, sau đó dùng ngưỡng để dự đoán nhãn.
#
# We use Iris petal width to predict whether a flower is Iris virginica, following the binary-classification example in the chapter.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, log_loss

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "lesson_4_6"
OUT.mkdir(parents=True, exist_ok=True)
iris = load_iris(as_frame=True)
X = iris.data[["petal width (cm)"]].to_numpy()
y = (iris.target_names[iris.target.to_numpy()] == "virginica").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)

# %% [markdown]
# ## 1. Sigmoid function
#
# The logistic function maps any real-valued score to a probability between 0 and 1.
# %%
def sigmoid(t):
    t = np.clip(t, -500, 500)
    return 1 / (1 + np.exp(-t))

scores = np.linspace(-8, 8, 400)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(scores, sigmoid(scores), lw=2)
ax.axhline(.5, color="gray", ls="--"); ax.axvline(0, color="gray", ls=":")
ax.set(xlabel="Logit / score", ylabel="Probability", title="The logistic (sigmoid) function", ylim=(-.03, 1.03))
ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT / "01_sigmoid_function.png", dpi=160); plt.close(fig)

# %% [markdown]
# ## 2. Fit a binary Logistic Regression classifier
#
# `C` is the inverse regularization strength in scikit-learn: smaller C means stronger regularization.
# %%
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
pred = (proba >= .5).astype(int)
metrics = {
    "test_accuracy": float(accuracy_score(y_test, pred)),
    "test_log_loss": float(log_loss(y_test, proba)),
    "intercept": float(model.intercept_[0]),
    "coefficient": float(model.coef_[0,0]),
    "decision_boundary_pet_width": float(-model.intercept_[0] / model.coef_[0,0]),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
}
(OUT / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
pd.DataFrame([metrics | {"confusion_matrix": json.dumps(metrics["confusion_matrix"])}]).to_csv(OUT / "logistic_metrics.csv", index=False)

# %% [markdown]
# ## 3. Plot estimated probabilities and the decision threshold
# %%
X_new = np.linspace(0, 2.8, 500).reshape(-1, 1)
p_new = model.predict_proba(X_new)
boundary = metrics["decision_boundary_pet_width"]
fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(X_train[:,0], y_train + np.random.RandomState(42).normal(0, .015, len(y_train)), c=y_train, cmap="coolwarm", s=22, alpha=.6, label="Training samples (jittered y)")
ax.plot(X_new[:,0], p_new[:,1], color="tab:green", lw=2.4, label="P(Iris virginica)")
ax.axhline(.5, color="gray", ls="--", label="0.5 threshold")
ax.axvline(boundary, color="black", ls=":", label=f"Decision boundary ≈ {boundary:.2f} cm")
ax.set(xlabel="Petal width (cm)", ylabel="Estimated probability / illustrative class", title="Binary Logistic Regression on Iris", ylim=(-.08, 1.08))
ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(OUT / "02_logistic_probabilities.png", dpi=160); plt.close(fig)

print(json.dumps(metrics, indent=2))
print("Classification report:\n", classification_report(y_test, pred, target_names=["Not virginica", "Virginica"]))
print(f"Outputs: {OUT}")
