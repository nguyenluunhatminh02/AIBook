# Lesson 7.2 — Bagging & Pasting

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
**Bagging and Pasting**: train song song trên mẫu con rồi trung bình —
bagging (bootstrap) vs pasting (không bootstrap), `max_samples`.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_2.html` | Trang học tương tác 5 khối, lab chọn config + variance chart |
| `generate_solutions.py` | 6 config bagging/pasting + 10-run variance + grids |
| `lesson_7_2_solutions.json` | Dữ liệu nhúng (comparison, runs, 4 grids) |
| `outputs/lesson_7_2_metrics.csv` | Bảng accuracy |
| `outputs/01_bagging_vs_pasting.png` | So sánh 6 config |
| `outputs/02_estimators_effect.png` | 10-run variance bagging vs cây đơn |
| `lesson_7_2_bagging_pasting.ipynb` | Notebook 8 cell: tái chạy 6 config + 10-run variance + đọc JSON/CSV |

## Setup & chạy

```bash
cd chapter7_2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_2.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_moons(500, noise=0.30, seed=42)`, split 75/25 stratify.

| Config | Train | Test |
| --- | --- | --- |
| single_tree | 100% | 92.0% |
| bagging n=10 | 98.1% | 90.4% |
| bagging n=50 | 100% | 91.2% |
| pasting n=50 | 100% | 92.0% |
| **bagging max_samples=0.5** | 95.2% | **92.8%** |
| pasting max_samples=0.5 | 99.2% | 91.2% |

- 10 runs: bagging×50 **mean 91.36% std 0.32%**; single tree mean 91.6% std 0.40%.
  Bagging variance nhỏ hơn ~20% — reduction có nhưng khiêm tốn trên dataset này.
- Best test: bagging với `max_samples=0.5` (92.8%) — sample fewer per
  estimator → diverse hơn.

## Bài học chính

1. **Bagging** = bootstrap (lấy lại có hoàn lại) → mỗi estimator thấy ~63% dữ liệu.
2. **Pasting** = không bootstrap → mỗi estimator thấy đúng `max_samples` phần.
3. Bagging giảm variance, KHÔNG giảm bias — benefit tùy dataset/base learner.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Bagging and Pasting.
