"""Lesson 5.1: Linear SVM classification (Iris)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svm_utils import output_dir, savefig, plot_decision_boundary

def main():
    iris = load_iris()
    X = iris.data[:, [2, 3]]
    y = (iris.target == 2).astype(int)  # Iris virginica vs. the other two species
    model = make_pipeline(StandardScaler(), LinearSVC(C=1, dual="auto", random_state=42, max_iter=20_000))
    model.fit(X, y)
    pred = model.predict(X)
    print("Iris binary classification: virginica vs. non-virginica")
    print("Training accuracy:", round(accuracy_score(y, pred), 4))
    print("Support vectors are available from the underlying LinearSVC only indirectly;")
    print("LinearSVC does not expose support_vectors_ like SVC does.")
    fig, ax = plt.subplots(figsize=(8, 6))
    plot_decision_boundary(ax, model, X, y,
                           "Linear SVM on Iris (StandardScaler in pipeline)")
    savefig(fig, "01_linear_svm_iris.png")
    df = pd.DataFrame({"actual": y, "predicted": pred})
    df.to_csv(output_dir() / "linear_svm_iris_predictions.csv", index=False)
    print("Saved outputs/01_linear_svm_iris.png and predictions CSV")

if __name__ == "__main__":
    main()
