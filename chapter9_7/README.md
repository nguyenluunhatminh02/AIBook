# Lesson 9.7 — Semi-Supervised Learning với Label Propagation

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Semi-supervised learning — kết hợp ít labeled data với nhiều unlabeled data để giảm chi phí annotation.
2. Label propagation bằng K-Means — chọn representative (điểm gần centroid) cho 50 cluster, gán nhãn thủ công, lan truyền sang toàn bộ cluster.
3. Representative labels vs random labels — cùng 50 nhãn, cách chọn điểm quyết định ~7.6 điểm % accuracy.
4. Partial propagation — lọc 1% điểm xa centroid nhất (percentile 99) để giảm nhiễu nhãn.
5. Trade-off — so sánh với full reference (train trên 1400 nhãn thật).

## Files

- `lesson_9_7_semi_supervised.ipynb` — notebook: chạy toàn bộ 5 kịch bản + đối chiếu JSON.
- `interactive_lesson_9_7.html` — browser lab: 50 ảnh đại diện + bar chart 5 kịch bản.
- `generate_solutions.py` — script sinh JSON + PNG (train K-Means + Logistic Regression).
- `lesson_9_7_solutions.json` — dữ liệu nhúng cho trang tương tác (kết quả đã xác minh).
- `outputs/lesson_9_7_semi_supervised.png` — biểu đồ 50 ảnh đại diện + bar chart.
- `requirements.txt` — dependencies (scikit-learn, matplotlib, numpy).

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Sinh JSON + biểu đồ cho trang tương tác
python generate_solutions.py

# Hoặc chạy notebook (chạy lại experiment + cross-check JSON)
jupyter notebook lesson_9_7_semi_supervised.ipynb
```

Open `interactive_lesson_9_7.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

## Verified results

Running the experiment (seed 42, this machine, Digits split 1400 train / 397 test) — khớp `lesson_9_7_solutions.json`:

| Scenario | Test accuracy | Labeled samples | Notes |
|----------|--------------|-----------------|-------|
| Baseline (random 50) | 75.82% | 50 | Random selection — kém nhất |
| Representative 50 | 83.38% | 50 | Centroid-based — tốt hơn 7.56 điểm % |
| All labels propagated | 86.90% | 1400 | Lan truyền từ 50 nhãn thủ công |
| Partial (99%) | 86.15% | 1350 | Giữ 1350/1400 mẫu (96.43%) |
| Full reference | 90.93% | 1400 | Upper bound (1400 nhãn thật) |

- Propagated-label accuracy (offline): **96.15%** — nhãn lan truyền đúng ~96% trên mẫu giữ lại.
- Gap partial vs full reference: **4.79** điểm phần trăm, nhưng tiết kiệm **96.43%** chi phí gán nhãn.

**Key observations:**

- Representative >> Random: cùng 50 nhãn, chọn điểm gần centroid đạt 83.38% vs 75.82% — representative phủ đều 50 cluster.
- Label propagation hiệu quả: từ 50 nhãn (3.57% chi phí) đạt 86.90%, gần full reference 90.93%.
- Partial không phải lúc nào cũng tốt hơn: lọc percentile 99 hạ accuracy từ 86.90% xuống 86.15% — propagated labels đã đúng 96.15%, lọc nhầm cả điểm đúng.
- Lưu ý: các con số thuộc dataset/split/random_state cụ thể của bài (Digits 1400/397, random_state=42) — không phải accuracy đảm bảo trên dataset khác.

## Technical details

- **Dataset**: Digits (1797 samples, 64 features, 10 classes)
- **Split**: 1400 train / 397 test (first 1400 shuffled)
- **K-Means**: n_clusters=50, random_state=42 — chỉ nhận `X_train`, không nhận nhãn
- **Classifier**: Logistic Regression (max_iter=10000, random_state=42)
- **Partial propagation**: percentile 99 (giữ 1350/1400 samples)

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, section 9.7 "Semi-Supervised Learning".
