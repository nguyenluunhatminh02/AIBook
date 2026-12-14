# Lesson 7.8 — Gradient Boosting

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
**Gradient Boosting**: fit cây trên residual sai số, lr × n_estimators
tradeoff, subsample (stochastic GB).

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_8.html` | Trang học tương tác 5 khối, lab chọn n_estimators + canvas grid |
| `lesson_7_8_gradient_boosting.ipynb` | Notebook 11 cell: theory → sweep n_estimators → đối chiếu JSON → feature importance |
| `generate_solutions.py` | Sweep 4 chiều (n, lr, depth, subsample) + grids |
| `lesson_7_8_solutions.json` | Dữ liệu nhúng (4 sweeps, 3 grids, feature_importances) |
| `outputs/lesson_7_8_metrics.csv` | Bảng accuracy |
| `outputs/01_gb_n_estimators.png` | Effect của n_estimators |
| `outputs/02_gb_max_depth.png` | Effect của max_depth |

## Setup & chạy

```bash
cd chapter7_8
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_8.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_moons(500, noise=0.30, seed=42)`, split 75/25 stratify.

**n_estimators** (lr=0.1, depth=3): 10→89.6%, **25→92.8%**, 50→91.2%, 100→90.4%, 200→90.4%, 500→90.4%.
- BEST test tại **n=25 (92.8%)** — nhiều cây hơn KHÔNG luôn tốt hơn (overfit).

**learning_rate** (n=100, depth=3): 0.01→89.6%, 0.05→91.2%, 0.1→90.4%, 0.2→91.2%, **0.5→92.0%**, 1.0→91.2%.
- BEST lr=0.5 (92.0%).

**max_depth** (n=100, lr=0.1): 1→88.0%, **2→92.8%**, 3→90.4%, 4→92.0%, 5→91.2%, 7→91.2%.
- BEST depth=2 (92.8%); depth=1 yếu nhất 88.0%.

**subsample** (n=100, lr=0.1, depth=3): 0.5→91.2% (train 99.2%), 0.7→90.4%, 0.8→90.4%, 1.0→90.4%.
- subsample=0.5 train thấp nhất nhưng test cao nhất — stochastic GB regularization nhẹ.

## Bài học chính

1. **GB fit residual**: mỗi cây mới sửa lỗi của ensemble trước.
2. **lr × n**: lr cao → fewer trees tốt hơn; lr thấp → cần nhiều trees.
3. **Subsample < 1.0** (stochastic GB) → regularization, chống overfit.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Gradient Boosting.
