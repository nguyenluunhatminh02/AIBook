from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score, train_test_split, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chapter3_utils import load_data, output_dir, plot_digit, save_json


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.3: multiclass classification and error analysis")
    parser.add_argument("--mnist", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=4000)
    args = parser.parse_args()
    X_train, X_test, y_train, y_test, image_shape, dataset_name = load_data(args.mnist, args.max_train_samples)

    sgd = make_pipeline(StandardScaler(), SGDClassifier(random_state=42, max_iter=1200, tol=1e-3))
    cv_scores = cross_val_score(sgd, X_train, y_train, cv=3, scoring="accuracy", n_jobs=-1)
    y_pred_cv = cross_val_predict(sgd, X_train, y_train, cv=3, n_jobs=-1)

    sgd.fit(X_train, y_train)
    y_test_pred = sgd.predict(X_test)

    # Demonstrate OvO vs OvR explicitly on a manageable training subset.
    sub_n = min(1200, len(X_train))
    ovo = OneVsOneClassifier(LinearSVC(random_state=42, max_iter=5000))
    ovr = OneVsRestClassifier(LinearSVC(random_state=42, max_iter=5000))
    ovo.fit(X_train[:sub_n], y_train[:sub_n]); ovr.fit(X_train[:sub_n], y_train[:sub_n])
    ovo_test_acc = accuracy_score(y_test, ovo.predict(X_test))
    ovr_test_acc = accuracy_score(y_test, ovr.predict(X_test))

    out = output_dir(__file__)
    ConfusionMatrixDisplay.from_predictions(y_train, y_pred_cv, normalize="true", values_format=".0%", cmap="Blues")
    plt.title("Normalized multiclass confusion matrix — SGD")
    plt.tight_layout(); plt.savefig(out / "01_normalized_confusion_matrix.png", dpi=160); plt.close()

    wrong = np.flatnonzero(y_test_pred != y_test)[:25]
    if len(wrong):
        ncols = 5; nrows = int(np.ceil(len(wrong) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(8, 1.7*nrows))
        axes = np.asarray(axes).reshape(-1)
        for ax, idx in zip(axes, wrong):
            ax.imshow(X_test[idx].reshape(image_shape), cmap="binary")
            ax.set_title(f"true:{y_test[idx]} pred:{y_test_pred[idx]}", fontsize=8)
            ax.axis("off")
        for ax in axes[len(wrong):]: ax.axis("off")
        fig.suptitle("Examples of multiclass errors")
        fig.tight_layout(); fig.savefig(out / "02_misclassified_examples.png", dpi=150); plt.close(fig)

    metrics = pd.DataFrame([
        {"model": "SGDClassifier (native multiclass / OvR strategy)", "cv_accuracy_mean": cv_scores.mean(), "test_accuracy": accuracy_score(y_test, y_test_pred), "base_estimators": 1},
        {"model": "OneVsOne(LinearSVC)", "cv_accuracy_mean": np.nan, "test_accuracy": ovo_test_acc, "base_estimators": ovo.n_classes_ * (ovo.n_classes_-1)//2},
        {"model": "OneVsRest(LinearSVC)", "cv_accuracy_mean": np.nan, "test_accuracy": ovr_test_acc, "base_estimators": len(ovr.estimators_)},
    ])
    metrics.to_csv(out / "multiclass_metrics.csv", index=False)
    save_json({"dataset": dataset_name, "cv_accuracy": cv_scores, "sgd_test_accuracy": accuracy_score(y_test, y_test_pred),
               "ovo_test_accuracy": ovo_test_acc, "ovr_test_accuracy": ovr_test_acc,
               "ovo_estimators": ovo.n_classes_*(ovo.n_classes_-1)//2, "ovr_estimators": len(ovr.estimators_),
               "classification_report": classification_report(y_test, y_test_pred, output_dict=True)}, out / "lesson_3_3_results.json")
    print(f"Dataset: {dataset_name}")
    print("SGD 3-fold CV accuracy:", np.round(cv_scores, 4))
    print("SGD test accuracy:", round(accuracy_score(y_test, y_test_pred), 4))
    print("OvO accuracy / estimators:", round(ovo_test_acc, 4), ovo.n_classes_*(ovo.n_classes_-1)//2)
    print("OvR accuracy / estimators:", round(ovr_test_acc, 4), len(ovr.estimators_))
    print(metrics.to_string(index=False))
    print("Outputs:", out)

if __name__ == "__main__": main()
