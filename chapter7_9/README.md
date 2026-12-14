# Lesson 7.9 — Gradient Boosting Tuning

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
tuning Gradient Boosting: GridSearchCV, early stopping, subsample.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_9.html` | Trang học tương tác 5 khối, lab line chart early stopping |
| `generate_solutions.py` | GridSearchCV + early stopping curve + subsample sweep |
| `lesson_7_9_solutions.json` | Dữ liệu nhúng (top10 grid, 50-point curve, subsample) |
| `outputs/lesson_7_9_metrics.csv` | Bảng accuracy |
| `outputs/01_grid_search.png` | Top 10 hyperparameter combos |
| `outputs/02_early_stopping.png` | Early stopping curve |

## Setup & chạy

```bash
cd chapter7_9
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_9.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_moons(500, noise=0.30, seed=42)`, split 75/25 stratify.

- **Baseline** (n=100, lr=0.1, depth=3): train 98.9% / test **90.4%**.
- **GridSearchCV** (cv=3, grid n∈{50,100,200} × lr∈{0.05,0.1,0.2} × depth∈{2,3}):
  - BEST: n=50, lr=0.1, depth=3 → CV 90.7% / test **91.2%** (+0.8 điểm vs baseline).
  - Top combos: (50,0.1,3) cv 90.7%, (50,0.2,3) cv 90.7%, (100,0.1,3) cv 90.4%.
- **Early stopping curve** (n=10..500, lr=0.1, depth=3): best test tại **n=30 → 92.8%**.
  - ⚠️ CẢNH BÁO: chọn n theo TEST curve là data leakage — thực tế dùng validation set.
- **subsample** (n=200, lr=0.1, depth=3): 0.5→91.2%, 0.7→91.2%, 0.8→90.4%, 0.9→91.2%, 1.0→90.4%.

## Bài học chính

1. **GridSearchCV**: tìm combo tốt nhất trên CV, không dùng test set.
2. **Early stopping**: dừng thêm trees khi validation ngừng cải thiện.
3. **Tuned GB** (91.2%) beat baseline (90.4%) nhưng improvement nhỏ — tune có giới hạn.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Gradient Boosting Tuning.
