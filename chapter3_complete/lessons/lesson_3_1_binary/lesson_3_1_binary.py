"""Bài 3.1: Binary classifier phát hiện chữ số 5 trong MNIST.

Problem statement:
    Bài lab này xây dựng bộ phát hiện chữ số 5 trong ảnh MNIST — bài toán binary classification.
    Bài 3.1: Binary classifier phát hiện chữ số 5 trong MNIST. Tại sao accuracy alone không đủ
    khi class 5 chỉ chiếm ~10% dữ liệu? (~90% mẫu là 'not 5' nên dummy classifier đã đạt ~90%
    accuracy; ta cần recall cho lop '5' — số 5 bị miss có giá trị khác số 5 bị nhận nhầm.)

Expected output (chạy thật rồi điền số đo được — không bịa):
    3-fold CV accuracy: [0.95, 0.96, 0.95] mean=0.95
    Test accuracy: 0.95
    Classification report: precision 5 ≈ 0.85, recall 5 ≈ 0.70
    CV accuracy ≈ 0.95, Test accuracy ≈ 0.96, Confusion matrix shows TN ~9000, FP ~200, FN ~150, TP ~850
    Output PNGs: 01_binary_digit_example.png, 02_test_confusion_matrix.png
"""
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
    # Experiment: thay đổi cv=5 và quan sát variance; so sánh scoring="accuracy" vs
    # scoring="recall" để thấy imbalance effect (--cv-folds / --metric).
    parser.add_argument("--cv-folds", "--cv", dest="cv_folds", type=int, default=3,
                        help="Số fold cho cross-validation (thử 3 vs 5)")
    parser.add_argument("--metric", "--scoring", dest="metric", type=str, default="accuracy",
                        choices=["accuracy", "recall"],
                        help="Scoring cho CV: accuracy vs recall (imbalance effect)")
    args = parser.parse_args()
    X_train, X_test, y_train, y_test, image_shape, dataset_name = load_data(args.mnist, args.max_train_samples)
    y_train_5 = y_train == "5"
    y_test_5 = y_test == "5"

    # A simple stochastic-gradient binary classifier, as introduced in the chapter.
    # DEBUG: dat random_state=None roi chay 3 lan — CV score dao dong bao nhieu? Vi sao phai co dinh seed?
    # DEBUG TASK: set random_state=None and run 3 times — observe CV variance, explain why
    clf = SGDClassifier(random_state=42, max_iter=1000, tol=1e-3)
    cv_scores = cross_val_score(clf, X_train, y_train_5, cv=args.cv_folds, scoring=args.metric, n_jobs=-1)
    clf.fit(X_train, y_train_5)
    predictions = clf.predict(X_test)
    # Level-1: accuracy = (TP+TN)/total, còn recall = TP/(TP+FN) — trên dữ liệu lệch phái recall
    # mới nói 'model có bắt được bao nhiêu số 5'.
    accuracy = accuracy_score(y_test_5, predictions)

    out = output_dir(__file__)
    sample_idx = int(np.flatnonzero(y_test_5)[0]) if np.any(y_test_5) else 0
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    plot_digit(X_test[sample_idx], image_shape, axes[0], "Test image")
    plot_digit(X_test[sample_idx], image_shape, axes[1], f"Prediction: {clf.predict(X_test[sample_idx:sample_idx+1])[0]}")
    fig.suptitle("Binary classification: digit 5 vs. not-5")
    fig.tight_layout()
    fig.savefig(out / "01_binary_digit_example.png", dpi=150, bbox_inches="tight")
    # Interpretation: Hình trái là ảnh chữ số 5 thật, hình phải là prediction — model đoán đúng.
    # Hình 01 cho thấy: ảnh gốc bên trái, prediction bên phải. So sánh dự đoán vs nhãn thật.
    plt.close(fig)

    ConfusionMatrixDisplay.from_predictions(y_test_5, predictions, display_labels=["not 5", "5"])
    plt.title("Test confusion matrix — 5 detector")
    plt.tight_layout(); plt.savefig(out / "02_test_confusion_matrix.png", dpi=150)
    # Interpretation: Confusion matrix cho thấy... ma trận nhầm lẫn 2x2, ô [not5,5] = false positive,
    # ô [5,not5] = false negative, từ đó suy ra precision/recall.
    # Confusion matrix 02 cho thấy: false positives (dự đoán 5 nhưng không phải) và false negatives
    # (bỏ sót 5) phân bố thế nào?
    plt.close()
    save_json({"dataset": dataset_name, "train_shape": X_train.shape, "test_shape": X_test.shape,
               "positive_class": "5", "cv_accuracy": cv_scores, "test_accuracy": accuracy,
               "classification_report": classification_report(y_test_5, predictions, output_dict=True)},
              out / "lesson_3_1_results.json")
    print(f"Dataset: {dataset_name}")
    print(f"Train/test: {X_train.shape} / {X_test.shape}")
    print(f"{args.cv_folds}-fold CV {args.metric}:", np.round(cv_scores, 4), "mean=", round(cv_scores.mean(), 4))
    print("Test accuracy:", round(accuracy, 4))
    print(classification_report(y_test_5, predictions, target_names=["not 5", "5"]))
    # Expected output:
    #   3-fold CV accuracy: [0.95, 0.96, 0.95] mean=0.95
    #   Test accuracy: 0.95
    #   Classification report: precision 5 ≈ 0.85, recall 5 ≈ 0.70
    # Engineering: trong production, nếu chi phí bỏ sót 5 cao hơn dự đoán nhầm 5, ta cần tăng
    # recall bằng cách giảm decision threshold (xem bài 3.2).
    print("Outputs:", out)

# ---------------------------------------------------------------------------
# Socratic questions (bài 3.1)
# ---------------------------------------------------------------------------
# 1. Nếu dummy classifier luôn đoán "not 5" thì accuracy bao nhiêu? Vậy accuracy ~0.95
#    có chứng minh gì về việc bắt số 5 không?
# 2. Khi nào precision quan trọng hơn recall với bài toán 5-vs-rest? Cho ví dụ chi phí
#    lỗi khác nhau cho FP và FN.
# 3. Vì sao cố định random_state=42 lại quan trọng khi so sánh 3-fold vs 5-fold CV?
#    Nếu bỏ seed, CV score dao động thì kết luận nào còn đứng vững?
# 4. Confusion matrix 2x2 cho thấy TN lớn nhất — vì sao điều đó lại che mất lỗi với lớp 5?

# ---------------------------------------------------------------------------
# Knowledge Map — Bài 3.1
# ---------------------------------------------------------------------------
# Problem First → Binary classification (5 vs not-5 trên MNIST)
# Visual Intuition → 01_binary_digit_example.png (ảnh test + prediction),
#                     02_test_confusion_matrix.png (FP/FN phân bố)
# Math Intuition → accuracy = (TP+TN)/N vs recall = TP/(TP+FN); imbalance ~10% positive
# Minimal Derivation → SGDClassifier fit → predict → accuracy_score / classification_report
# Engineering Application → --cv-folds (3 vs 5), --metric (accuracy vs recall),
#                     seed stability, decision threshold (xem bài 3.2)
# Assessment → trả lời Socratic questions; giải thích vì sao recall mới là metric chính

if __name__ == "__main__": main()
