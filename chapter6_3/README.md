# Lesson 6.3 — Regularization

Bài thực hành Chapter 6 theo sách *Hands-On Machine Learning* (Aurélien Géron),
phần **Regularization Hyperparameters**: vì sao cây unrestricted overfit trên
dữ liệu nhiễu, và 5 tham số kiểm chế — `max_depth`, `min_samples_leaf`,
`min_samples_split`, `max_leaf_nodes`, `ccp_alpha`.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_6_3.html` | Trang học tương tác 5 khối, lab đổi param + vẽ boundary |
| `lesson_6_3_regularization.ipynb` | Notebook tái hiện experiment: grid 24 config + CCP + boundary |
| `generate_solutions.py` | Grid 21 config regularization + hold-out + biểu đồ |
| `lesson_6_3_solutions.json` | 21 cây nhúng cho demo HTML |
| `outputs/lesson_6_3_metrics.csv` | Bảng train/test theo từng config |
| `outputs/01_overfitting_noisy.png` | Boundary: overfit vs depth=3 vs msl=40 |
| `outputs/02_regularization_grid.png` | Train/test accuracy theo depth và msl |

## Setup & chạy

```bash
cd chapter6_3
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_6_3.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_classification(500 samples, 2 features, flip_y=0.08,
class_sep=0.8, seed=42)`, hold-out 75/25 stratify seed 42.

| Config | Train | Test | Leaves |
| --- | --- | --- | --- |
| max_depth=None (unrestricted) | 100.0% | 80.0% | 50 |
| max_depth=3 | 89.6% | 85.6% | 8 |
| **max_leaf_nodes=8** | **92.0%** | **88.0%** | 8 |
| min_samples_leaf=15 | 89.3% | 86.4% | 16 |
| min_samples_leaf=40 | 85.3% | 80.8% | 8 |

- Unrestricted: train 100% / test 80% — **gap 20 điểm** (overfit nặng).
- **max_leaf_nodes=8 đạt test 88.0% tốt nhất** trong toàn bộ 21 config.
- `ccp_alpha=0.004177`: train 94.7% / test 84.0% (pruning hữu ích nhưng
  không beat best config trên dataset này).

## Bài học chính

1. **Mọi tham số qui hoạch đều giúp** — nhưng không phải tham số nào cũng
   bằng nhau; `max_leaf_nodes` cho kết quả tốt nhất ở đây.
2. **Train accuracy không phải mục tiêu** — chọn config theo test accuracy.
3. **Grid search thực tế**: thử nhiều param, luôn so train/test gap.

Tham khảo: Aurélien Géron, *Hands-On Machine Learning*, Ch.6 — Regularization
Hyperparameters. Bước tiếp theo: **Lesson 6.4 — Decision Tree Regression**.
