from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chapter3_utils import load_data, output_dir, plot_digit, save_json


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.1: MNIST and a binary 5-detector")
    parser.add_argument("--mnist", action="store_true", help="Fetch full 70,000-image MNIST from OpenML")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional training subset size")
    args = parser.parse_args()
    X_train, X_test, y_train, y_test, image_shape, dataset_name = load_data(args.mnist, args.max_train_samples)
    y_train_5 = y_train == "5"
    y_test_5 = y_test == "5"

    # A simple stochastic-gradient binary classifier, as introduced in the chapter.
    clf = SGDClassifier(random_state=42, max_iter=1000, tol=1e-3)
    cv_scores = cross_val_score(clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1)
    clf.fit(X_train, y_train_5)
    predictions = clf.predict(X_test)
    accuracy = accuracy_score(y_test_5, predictions)

    out = output_dir(__file__)
    sample_idx = int(np.flatnonzero(y_test_5)[0]) if np.any(y_test_5) else 0
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    plot_digit(X_test[sample_idx], image_shape, axes[0], "Test image")
    plot_digit(X_test[sample_idx], image_shape, axes[1], f"Prediction: {clf.predict(X_test[sample_idx:sample_idx+1])[0]}")
    fig.suptitle("Binary classification: digit 5 vs. not-5")
    fig.tight_layout()
    fig.savefig(out / "01_binary_digit_example.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    ConfusionMatrixDisplay.from_predictions(y_test_5, predictions, display_labels=["not 5", "5"])
    plt.title("Test confusion matrix — 5 detector")
    plt.tight_layout(); plt.savefig(out / "02_test_confusion_matrix.png", dpi=150); plt.close()
    save_json({"dataset": dataset_name, "train_shape": X_train.shape, "test_shape": X_test.shape,
               "positive_class": "5", "cv_accuracy": cv_scores, "test_accuracy": accuracy,
               "classification_report": classification_report(y_test_5, predictions, output_dict=True)},
              out / "lesson_3_1_results.json")
    print(f"Dataset: {dataset_name}")
    print(f"Train/test: {X_train.shape} / {X_test.shape}")
    print("3-fold CV accuracy:", np.round(cv_scores, 4), "mean=", round(cv_scores.mean(), 4))
    print("Test accuracy:", round(accuracy, 4))
    print(classification_report(y_test_5, predictions, target_names=["not 5", "5"]))
    print("Outputs:", out)

if __name__ == "__main__": main()
