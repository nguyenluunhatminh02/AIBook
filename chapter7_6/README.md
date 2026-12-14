# Lesson 7.6 — Feature Importance

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
**Feature Importance**: impurity-based importance (MDI) biased với
high-cardinality feature; permutation importance đáng tin hơn.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_6.html` | Trang học tương tác 5 khối, lab bar chart tree vs RF |
| `generate_solutions.py` | Tree/RF impurity + permutation importance + bias demo |
| `lesson_7_6_solutions.json` | Dữ liệu nhúng (importance 30 features × 4 kiểu) |
| `outputs/lesson_7_6_metrics.csv` | Bảng importance đầy đủ |
| `outputs/01_importance_comparison.png` | Tree vs RF importance top 15 |
| `outputs/02_high_cardinality_bias.png` | Bias demo: noise feature |

## Setup & chạy

```bash
cd chapter7_6
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_6.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: **breast_cancer** (569×30), split 75/25 stratify.

**High-cardinality bias demo** (thêm 1 feature noise thuần):
- Tree importance của noise = **0.0327**
- RF importance của noise = **0.0027**
- → Tree biased **~12× mạnh hơn** RF với feature nhiều unique values.

**Top RF impurity importance:**
| Feature | Tree | RF |
| --- | --- | --- |
| worst area | 0.009 | 0.1497 |
| worst concave points | 0.1168 | 0.1272 |
| mean concave points | 0.0135 | 0.1046 |
| worst radius | **0.6955** | 0.087 |
| worst perimeter | 0.0 | 0.0803 |

- Tree concentrate **70%** vào worst radius; RF spread đều hơn.
- Permutation importance trên test: nhiều giá trị gần 0 hoặc âm — feature correlated → permutation không làm giảm accuracy nhiều.

## Bài học chính

1. **MDI (impurity) importance**: nhanh nhưng biased với high-cardinality.
2. **Permutation importance**: shuffle 1 feature → accuracy drop; unbiased nhưng chậm hơn.
3. RF importance đáng tin hơn single tree vì average over many trees.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Feature Importance.
