# Lesson 9.17 — Other Anomaly / Novelty Detection Algorithms

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. EllipticEnvelope (Fast-MCD) — robust covariance estimation, assumes Gaussian.
2. Isolation Forest — random binary trees, anomaly isolated faster (shorter path).
3. LOF (novelty=True) — local density comparison, novelty mode for unseen test data.
4. One-Class SVM — RBF kernel, separates data from origin in feature space.
5. PCA reconstruction error — anomaly has high error if data lies on low-dim subspace.
6. Precision / recall / F1 comparison on same 2D test set.
7. Novelty vs outlier detection: train on clean data, evaluate on test with labelled anomalies.

## Files

- `interactive_lesson_9_17.html` — browser lab: 4 detector comparison + PCA experiment.
- `generate_solutions.py` — script that generates all data (4 detectors + PCA).
- `lesson_9_17_solutions.json` — 367KB payload for HTML lab.
- `lesson_9_17_anomaly_detection.ipynb` — Jupyter notebook reproducing key experiments.
- `outputs/anomaly_comparison.png` — 2x3 comparison figure from the real run.
- `outputs/detector_metrics.png` — precision / recall bar chart.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
```

Open `interactive_lesson_9_17.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

To run the notebook:

```bash
jupyter notebook lesson_9_17_anomaly_detection.ipynb
```

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, 2D dataset: 1400 clean train + 620 test):

**2D anomaly detection comparison** (500 normal + 120 anomaly in test):

| Model | Precision | Recall | F1 | TN | FP | FN | TP |
|-------|-----------|--------|----|----|----|----|----|
| EllipticEnvelope (Fast-MCD) | 0.679 | 0.775 | 0.724 | 456 | 44 | 27 | 93 |
| Isolation Forest | 0.692 | 0.842 | 0.759 | 455 | 45 | 19 | 101 |
| LOF (novelty=True) | 0.697 | 0.825 | 0.756 | 457 | 43 | 21 | 99 |
| One-Class SVM | 0.718 | 0.850 | 0.779 | 460 | 40 | 18 | 102 |

**PCA reconstruction-error experiment** (separate 12D dataset, 900 train + 370 test):
- PCA components: 3 / 12
- Explained variance ratios: [0.528, 0.282, 0.177], total = 0.988
- Training-calibrated 97.5th percentile threshold: 0.0344
- Precision: 0.933 | Recall: 1.000 | F1: 0.966
- TN=295, FP=5, FN=0, TP=70

**Key observations:**
- One-Class SVM có precision cao nhất (0.718) — conservative, ít false positive.
- Isolation Forest có recall cao nhất (0.842) — bắt được nhiều anomaly hơn.
- PCA đạt P=0.933 R=1.000 trên 12D vì dữ liệu có cấu trúc subspace rõ ràng (3 latent dims).
- 4 detectors trên 2D trade-off giữa precision và recall — không có model thắng tuyệt đối.
- Decision function scores không so sánh được giữa các models.

## Important interpretation notes

- **Novelty vs outlier mode**: tất cả models trong bài này được fit trên tập train sạch (novelty detection). Nếu dùng outlier detection, fit trên data có sẵn anomaly.
- **Contamination parameter**: 0.08 là illustrative setting, không phải ground truth. Trong thực tế, chọn dựa trên domain knowledge hoặc validation set.
- **PCA chỉ thắng khi data có subspace structure**: nếu dữ liệu 2D không có latent structure, PCA reconstruction error sẽ không hiệu quả.
- **Threshold calibration**: PCA threshold được tính từ P97.5 của train errors, không dùng test labels. Đây là unsupervised approach.
- **Precision vs recall trade-off**: trong thực tế, chọn model dựa trên cost của false positive (alarm fatigue) vs false negative (missed anomaly).

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, section "Other Anomaly Detection Algorithms".
