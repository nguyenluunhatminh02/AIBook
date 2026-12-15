# Lesson 6.2 — CART Training Algorithm

Bài thực hành Chapter 6 theo sách *Hands-On Machine Learning* (Aurélien Géron),
phần **CART Training Algorithm**: cây quyết định chọn split như thế nào —
duyệt mọi feature × mọi ngưỡng, chọn split giảm weighted impurity nhiều nhất,
và sự khác biệt giữa Gini impurity với Entropy.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_6_2.html` | Trang học tương tác 5 khối (Theory → Assessment) |
| `lesson_6_2_cart_training.ipynb` | Notebook bài học CART (fit, export, visualize) |
| `generate_solutions.py` | Sinh 119 root split candidates + 6 cây gini/entropy + biểu đồ |
| `lesson_6_2_solutions.json` | Dữ liệu nhúng cho demo HTML (trình duyệt không `.fit()`) |
| `requirements.txt` | Dependency cho `generate_solutions.py` (scikit-learn, matplotlib, pandas) |
| `outputs/lesson_6_2_metrics.csv` | Bảng accuracy hold-out |
| `outputs/01_root_split_candidates.png` | Top 10 root split theo impurity decrease |
| `outputs/02_gini_vs_entropy.png` | So sánh cây gini vs entropy (depth=3) |

## Setup & chạy

```bash
cd chapter6_2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py          # sinh JSON + CSV + biểu đồ
# mở interactive_lesson_6_2.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: Iris **4 features**, 150 mẫu, split 75/25 stratify seed 42.

- **119 root split candidates**; best: `petal length ≤ 2.45` và
  `petal width ≤ 0.8` cùng weighted_gini = **0.3333** (tied — cùng tách setosa).
- Root gini = **0.666667**, root entropy = **1.584963**.
- Node [0, 50, 50]: entropy = **1.0**, gini = **0.5**.
- Gini vs entropy trên Iris 4-feature: **full trees identical structure**.
- Hold-out: depth=2 → 96.0%/94.7%; depth=3 → 97.3%/94.7%; depth=None → 100%/100%.

## Bài học chính

1. **CART exhaustive**: mỗi node thử mọi (feature, ngưỡng), chọn weighted
   impurity nhỏ nhất — greedy, không quay lui.
2. **Weighted impurity** ngăn split 1 mẫu luôn thắng: n_child/n_parent buộc
   split phải cải thiện trên toàn bộ dữ liệu.
3. **Gini hay Entropy** thường cho cùng cây — khác biệt chủ yếu là chi phí
   tính toán (Gini không có log).

Tham khảo: Aurélien Géron, *Hands-On Machine Learning*, Ch.6 — The CART
Training Algorithm. Bước tiếp theo: **Lesson 6.3 — Regularization**.
