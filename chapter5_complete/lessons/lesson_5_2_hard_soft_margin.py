"""Lesson 5.2: hard-margin feasibility and soft-margin SVM."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from sklearn.datasets import make_blobs
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svm_utils import output_dir, savefig

def hard_margin_feasible(X, y):
    """Check feasibility of y_i (w.x_i + b) >= 1 via linear programming."""
    X_aug = np.c_[X, np.ones(len(X))]
    A_ub = -(y[:, None] * X_aug)
    result = linprog(c=np.zeros(X_aug.shape[1]), A_ub=A_ub,
                     b_ub=-np.ones(len(X)), bounds=[(None, None)] * X_aug.shape[1], method="highs")
    return bool(result.success)

def main():
    X, y01 = make_blobs(n_samples=60, centers=[(-2, 0), (2, 0)],
                        cluster_std=0.65, random_state=42)
    y = np.where(y01 == 0, -1, 1)
    # Add a duplicate feature vector with the opposite label: no deterministic linear separator can satisfy both.
    duplicate_index = 7
    X_conflict = np.vstack([X, X[duplicate_index]])
    y_conflict = np.r_[y, -y[duplicate_index]]
    print("Hard-margin feasible on clean data:", hard_margin_feasible(X, y))
    print("Hard-margin feasible with contradictory duplicate:", hard_margin_feasible(X_conflict, y_conflict))
    rows=[]
    for C in [0.01, 0.1, 1, 10, 100]:
        model = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C))
        model.fit(X_conflict, y_conflict)
        Z = model.named_steps["standardscaler"].transform(X_conflict)
        svc = model.named_steps["svc"]
        signed = y_conflict * svc.decision_function(Z)
        rows.append({"C": C, "train_accuracy": accuracy_score(y_conflict, model.predict(X_conflict)),
                     "margin_violations": int(np.sum(signed < 1 - 1e-7)),
                     "misclassified": int(np.sum(signed < -1e-7)),
                     "support_vectors": int(len(svc.support_)),
                     "hinge_loss_sum": float(np.maximum(0, 1-signed).sum())})
    df=pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(output_dir()/"soft_margin_C_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(8,6))
    ax.scatter(X_conflict[y_conflict==-1,0], X_conflict[y_conflict==-1,1], label="Class -1", alpha=.85)
    ax.scatter(X_conflict[y_conflict==1,0], X_conflict[y_conflict==1,1], label="Class +1", alpha=.85)
    ax.scatter(X_conflict[-1,0], X_conflict[-1,1], s=220, facecolors="none", edgecolors="red", linewidths=2,
               label="Contradictory duplicate")
    ax.annotate("same X, opposite label", xy=X_conflict[-1], xytext=(X_conflict[-1,0]-1.7, X_conflict[-1,1]+1.0),
                arrowprops={"arrowstyle":"->", "color":"red"}, color="red")
    ax.set_title("Hard margin is infeasible with contradictory labels")
    ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2"); ax.legend()
    savefig(fig,"02_hard_margin_infeasible.png")
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(df.C, df.margin_violations, marker="o", label="Margin violations")
    ax.plot(df.C, df.support_vectors, marker="s", label="Support vectors")
    ax.set_xscale("log"); ax.set_xlabel("C (log scale)"); ax.set_ylabel("Count")
    ax.set_title("Soft-margin behavior as C changes"); ax.legend()
    savefig(fig,"03_soft_margin_C_effect.png")
    print("Saved soft_margin_C_comparison.csv and plots")

if __name__ == "__main__":
    main()
