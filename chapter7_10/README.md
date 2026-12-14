# Lesson 7.10 — Stacking & Ensemble Comparison

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
**Stacking**: meta-learner học blend base predictions; so sánh toàn bộ
ensemble vs mô hình đơn — khi nào ensemble KHÔNG giúp.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_10.html` | Trang học tương tác 5 khối, lab sortable table + bar chart |
| `lesson_7_10_stacking_ensemble_comparison.ipynb` | Notebook 11 cells: theory + tái lập 10 mô hình + checklist |
| `generate_solutions.py` | Train 10 mô hình (6 base + voting + stacking + bagged GB) |
| `lesson_7_10_solutions.json` | Dữ liệu nhúng (comparison 10 dòng sort theo test) |
| `outputs/lesson_7_10_metrics.csv` | Bảng accuracy |
| `outputs/01_ensemble_comparison.png` | Bar chart 10 mô hình |
| `outputs/02_stacking_architecture.png` | Train vs test gap |

## Setup & chạy

```bash
cd chapter7_10
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_10.html trong trình duyệt
jupyter notebook lesson_7_10_stacking_ensemble_comparison.ipynb   # hoặc VS Code / Colab
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_moons(500, noise=0.30, seed=42)`, split 75/25 stratify.

**10 mô hình sort theo test GIẢM DẪN:**

| Model | Train | Test |
| --- | --- | --- |
| knn | 92.8% | **92.0%** |
| tree | 100% | **92.0%** |
| hard_voting | 97.6% | **92.0%** |
| soft_voting | 96.8% | **92.0%** |
| bagged_gb | 94.7% | **92.0%** |
| svc_rbf | 92.8% | 91.2% |
| stacking | 95.5% | 91.2% |
| rf | 100% | 90.4% |
| gb | 98.9% | 90.4% |
| log_reg | 85.1% | 83.2% |

- **NHIỀU mô hình TIE ở 92.0%** (knn, tree, hard_voting, soft_voting, bagged_gb).
- **Stacking (91.2%) KHÔNG thắng** — meta-learner không tự động cải thiện.
- **RF/GB (90.4%) THẤP hơn tree đơn (92.0%)** — ensemble không tự động tốt hơn.
- log_reg yếu nhất 83.2% (gap 8.8 điểm).
- Stacking: base = [rf, gb, svc_rbf], final = LogisticRegression, cv=5, predict_proba.

## Bài học chính

1. **Stacking**: meta-learner (logistic) học blend từ base predictions.
2. **Không có ensemble nào tự động thắng** — cần diversity + calibrated base.
3. **Kết quả trung thực**: trên dataset này, nhiều mô hình tie; stacking không help; tree đơn cạnh tranh tốt.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Stacking.
