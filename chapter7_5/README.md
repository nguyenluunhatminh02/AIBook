# Lesson 7.5 — Random Forest

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
**Random Forest**: Bagging + random feature subset tại mỗi split —
mô hình ensemble mạnh nhất cho tabular data.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_5.html` | Trang học tương tác 5 khối, lab RF vs tree + tree explorer |
| `generate_solutions.py` | RF vs single tree + n_estimators sweep + feature importance |
| `lesson_7_5_solutions.json` | Dữ liệu nhúng (comparison, sweep, importance, sample_tree) |
| `outputs/lesson_7_5_metrics.csv` | Bảng accuracy |
| `outputs/01_rf_vs_tree.png` | RF vs single tree |
| `outputs/02_n_estimators_sweep.png` | Effect của số cây |

## Setup & chạy

```bash
cd chapter7_5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_5.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: **breast_cancer** (569×30), split 75/25 stratify.

| Model | Train | Test | Depth | Leaves |
| --- | --- | --- | --- | --- |
| single_tree | 100% | 92.3% | 7 | 18 |
| **random_forest_100** | 100% | **95.8%** | 7 (avg) | 17 (avg) |

- **RF oob_score = 96.2%** (gần test 95.8%) — OOB hoạt động tốt.
- n_estimators sweep test: 1→92.3%, 5→93.7%, 10→95.1%, **20→95.8%**, 50→95.1%, 100→95.8%, 500→95.8% — plateau từ ~20 cây.
- RF thắng cây đơn **+3.5 điểm test** (92.3% → 95.8%).

## Bài học chính

1. **RF = Bagging + `max_features=sqrt(n)`** tại mỗi split → diversity cao hơn bagging thường.
2. **n_estimators**: thêm cây giúp đến ~20-50, sau đó plateau — không cần 1000+.
3. **OOB score** thay thế validation khi dùng RF.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Random Forests.
