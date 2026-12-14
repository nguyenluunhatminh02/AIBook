from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score, recall_score,
    f1_score, precision_recall_curve, roc_curve, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chapter3_utils import load_data, output_dir, save_json


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.2: classifier performance measures")
    parser.add_argument("--mnist", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    args = parser.parse_args()
    X_train, X_test, y_train, y_test, _, dataset_name = load_data(args.mnist, args.max_train_samples)
    y_train_5 = y_train == "5"
    y_test_5 = y_test == "5"
    clf = make_pipeline(StandardScaler(), SGDClassifier(random_state=42, max_iter=1000, tol=1e-3))
    dummy = DummyClassifier(strategy="most_frequent")

    cv_acc = cross_val_score(clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1)
    dummy_acc = cross_val_score(dummy, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1)
    y_pred = cross_val_predict(clf, X_train, y_train_5, cv=3, n_jobs=-1)
    y_scores = cross_val_predict(clf, X_train, y_train_5, cv=3, method="decision_function", n_jobs=-1)

    precision, recall, thresholds = precision_recall_curve(y_train_5, y_scores)
    fpr, tpr, roc_thresholds = roc_curve(y_train_5, y_scores)
    roc_auc = roc_auc_score(y_train_5, y_scores)
    # Find a threshold that reaches >= 90% precision, where available.
    valid = np.flatnonzero(precision[:-1] >= 0.90)
    threshold_90 = float(thresholds[valid[-1]]) if len(valid) else None

    # Out-of-fold Random Forest probabilities for a fair PR/ROC curve comparison.
    forest = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    forest_oof_proba = cross_val_predict(forest, X_train, y_train_5, cv=3,
                                         method="predict_proba", n_jobs=-1)[:, 1]
    forest_precision, forest_recall, _ = precision_recall_curve(y_train_5, forest_oof_proba)
    forest_fpr, forest_tpr, _ = roc_curve(y_train_5, forest_oof_proba)
    forest_oof_auc = roc_auc_score(y_train_5, forest_oof_proba)
    # A final hold-out score is also useful as a separate estimate.
    forest.fit(X_train, y_train_5)
    forest_proba = forest.predict_proba(X_test)[:, 1]
    forest_pred = forest_proba >= 0.5
    forest_auc = roc_auc_score(y_test_5, forest_proba)

    rows = [
        {"model": "SGDClassifier CV", "accuracy": cv_acc.mean(), "precision": precision_score(y_train_5, y_pred),
         "recall": recall_score(y_train_5, y_pred), "f1": f1_score(y_train_5, y_pred), "roc_auc": roc_auc},
        {"model": "Dummy most_frequent CV", "accuracy": dummy_acc.mean(), "precision": np.nan,
         "recall": 0.0, "f1": 0.0, "roc_auc": 0.5},
        {"model": "RandomForest OOF", "accuracy": np.nan, "precision": np.nan,
         "recall": np.nan, "f1": np.nan, "roc_auc": forest_oof_auc},
        {"model": "RandomForest test", "accuracy": accuracy_score(y_test_5, forest_pred),
         "precision": precision_score(y_test_5, forest_pred, zero_division=0),
         "recall": recall_score(y_test_5, forest_pred, zero_division=0),
         "f1": f1_score(y_test_5, forest_pred, zero_division=0), "roc_auc": forest_auc},
    ]
    metrics = pd.DataFrame(rows)
    out = output_dir(__file__)
    metrics.to_csv(out / "performance_metrics.csv", index=False)

    ConfusionMatrixDisplay.from_predictions(y_train_5, y_pred, display_labels=["not 5", "5"])
    plt.title("Cross-validated confusion matrix")
    plt.tight_layout(); plt.savefig(out / "01_confusion_matrix.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, label="SGDClassifier")
    ax.plot(forest_recall, forest_precision, label="Random Forest")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–Recall curve (out-of-fold scores)")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out / "02_precision_recall_curve.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"SGDClassifier (AUC={roc_auc:.3f})")
    ax.plot(forest_fpr, forest_tpr, label=f"Random Forest (AUC={forest_oof_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random baseline")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC curve")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out / "03_roc_curve.png", dpi=150); plt.close(fig)

    save_json({"dataset": dataset_name, "cv_accuracy": cv_acc, "dummy_cv_accuracy": dummy_acc,
               "confusion_matrix": confusion_matrix(y_train_5, y_pred), "precision": precision_score(y_train_5, y_pred),
               "recall": recall_score(y_train_5, y_pred), "f1": f1_score(y_train_5, y_pred),
               "roc_auc": roc_auc, "threshold_for_precision_90": threshold_90,
               "forest_oof_roc_auc": forest_oof_auc, "forest_test_roc_auc": forest_auc}, out / "lesson_3_2_results.json")
    print(f"Dataset: {dataset_name}")
    print("SGD CV accuracy:", np.round(cv_acc, 4), "mean", round(cv_acc.mean(), 4))
    print("Dummy CV accuracy:", np.round(dummy_acc, 4), "mean", round(dummy_acc.mean(), 4))
    print("SGD precision / recall / F1 / ROC-AUC:", *(round(v, 4) for v in [precision_score(y_train_5, y_pred), recall_score(y_train_5, y_pred), f1_score(y_train_5, y_pred), roc_auc]))
    print("Threshold with >=90% precision:", threshold_90)
    print("Random Forest OOF ROC-AUC:", round(forest_oof_auc, 4))
    print("Random Forest test ROC-AUC:", round(forest_auc, 4))
    print(metrics.to_string(index=False))
    print("Outputs:", out)

if __name__ == "__main__": main()
