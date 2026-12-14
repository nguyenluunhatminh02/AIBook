# Lesson 6.6 — Trees in Practice

Bài thực hành tổng kết Chapter 6 theo sách *Hands-On Machine Learning*
(Aurélien Géron): **feature importance**, so sánh mô hình thực tế
(tree vs linear vs SVM vs kNN vs Random Forest), vì sao cây **không cần
scaling**, và khi nào dùng ensemble.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_6_6.html` | Trang học tương tác 5 khối, lab so sánh mô hình + importance |
| `generate_solutions.py` | 6 mô hình trên Wine + importance tree/RF + biểu đồ |
| `lesson_6_6_solutions.json` | Dữ liệu nhúng cho demo HTML |
| `outputs/lesson_6_6_metrics.csv` | Bảng accuracy + fit time |
| `outputs/01_feature_importance.png` | So sánh importance tree vs Random Forest |
| `outputs/02_model_comparison.png` | Accuracy + training time 6 mô hình |

## Setup & chạy

```bash
cd chapter6_6
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_6_6.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: **Wine** (178 mẫu, 13 features, 3 lớp), hold-out 75/25 stratify seed 42.

| Model | Train | Test | Fit time |
| --- | --- | --- | --- |
| DecisionTree (depth=None) | 100.0% | 95.6% | 1.7 ms |
| DecisionTree (depth=3) | 99.2% | 95.6% | 1.3 ms |
| **LogisticRegression + Scale** | 100.0% | **100.0%** | 6.6 ms |
| SVM (RBF, scaled) | 100.0% | 97.8% | 3.2 ms |
| kNN (k=5, scaled) | 99.2% | 93.3% | 2.7 ms |
| **RandomForest (100 trees)** | 100.0% | **100.0%** | 161.5 ms |

- **Tree accuracy giống hệt có/không StandardScaler** (đã verify) — thứ tự
  threshold không đổi khi scale tuyến tính.
- Feature importance (single tree): **proline 38.3% + od280 31.2%** = 69.5%
  tổng — cây tập trung vào 2 feature. Random Forest spread đều hơn
  (flavanoids 19.5%, alcohol 14.2%).
- RF test 100% nhưng **chậm ~100×** cây đơn (161.5 ms vs 1.7 ms).

## Bài học chính

1. **Không cần scaling cho cây** — trái với SVM/kNN/logistic; thêm scaler
   vô ích (và có thể làm mất interpretable của feature).
2. **Cây đơn nhanh + interpretable nhưng có thể thua model tuyến tính**
   (Wine: 95.6% vs 100%) — luôn có baseline.
3. **Importance của cây single bị bias** toward high-cardinality feature;
   RF importance đáng tin hơn. Đây là bước đệm tới Chapter 7 — ensembles.

Tham khảo: Aurélien Géron, *Hands-On Machine Learning*, Ch.6 (kết thúc) —
sang Ch.7 Random Forests & Gradient Boosting.
