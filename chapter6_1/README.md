# Lesson 6.1 — First Decision Tree

Bài thực hành mở đầu Chapter 6, đi theo sách *Hands-On Machine Learning with
Scikit-Learn, Keras, and TensorFlow* (Aurélien Géron), phần **Decision
Trees** — ví dụ Iris kinh điển: `DecisionTreeClassifier(max_depth=2)` trên
hai feature petal length + petal width. Trọng tâm: cây quyết định học các
bước phân chia bằng Gini impurity như thế nào, vì sao depth=2 đạt 96%
train accuracy, và điều gì xảy khi cây mọc tự do (overfit).

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_6_1.html` | Trang học tương tác 5 khối (Theory → Assessment), đổi depth/criterion/min_samples_leaf |
| `lesson_6_1_decision_tree.ipynb` | Notebook bài học: fit cây depth=2, export_text, dự đoán, plot_tree, hold-out sweep + checklist |
| `lesson_6_1_decision_tree.py` | Script gốc (cùng bản ở thư mục cha) — chạy toàn bộ ví dụ sách |
| `generate_solutions.py` | Train trước 17 cây + hold-out metrics (20 config), xuất JSON và biểu đồ |
| `lesson_6_1_solutions.json` | 17 cây đã train cho demo HTML (trình duyệt traverse cây, không `.fit()`) |
| `outputs/lesson_6_1_metrics.csv` | Bảng accuracy hold-out (75/25) |
| `outputs/01_tree_max_depth2.png` | Cây quyết định max_depth=2 (plot_tree) |
| `outputs/02_boundary_depth_comparison.png` | Ranh giới quyết định: depth 1 / 2 / None |
| `outputs/03_regularization_curve.png` | Train vs test accuracy theo max_depth |

## Setup

```bash
cd chapter6_1

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Chạy

```bash
# Cách 1: script ví dụ sách (dataset, fit, export_text, predict, plot_tree)
python lesson_6_1_decision_tree.py

# Cách 2: sinh lại dữ liệu cho trang tương tác (JSON + CSV + 3 biểu đồ)
python generate_solutions.py

# Cách 3: mở trang tương tác (trình duyệt, không cần server)
#   mở trực tiếp interactive_lesson_6_1.html
```

Thứ tự học đề xuất: chạy `lesson_6_1_decision_tree.py` để thấy output thật
(training accuracy 0.960, depth 2, 3 leaves, export_text, 3 dự đoán mẫu), rồi
mở `interactive_lesson_6_1.html` — đổi `max_depth`, `criterion`,
`min_samples_leaf` để quan sát ranh giới quyết định và cấu trúc cây đồng
thời. Trang HTML dùng 17 mô hình đã train bằng scikit-learn, lưu tham số vào
JSON; trình duyệt chỉ traverse cây nhúng, không `.fit()` trong browser.

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: Iris 2 feature (`petal length`, `petal width`), 150 mẫu, 3 lớp
50/50/50. Hold-out 75% train / 25% test (stratify, seed 42).

| Config (gini, msl=1) | Train acc | Test acc |
| --- | --- | --- |
| max_depth=1 | 67.0% | 65.8% |
| **max_depth=2 (ví dụ sách)** | **96.4%** | **94.7%** |
| max_depth=3 | 98.2% | 92.1% |
| max_depth=5 | 99.1% | 92.1% |
| max_depth=None (mọc tự do) | 99.1% | 92.1% |

- Ví dụ sách (`max_depth=2` fit trên toàn bộ 150 mẫu): train accuracy
  **0.960**, depth 2, **3 leaves** — khớp output `lesson_6_1_decision_tree.py`.
- Root gini = 1 − 3×(1/3)² = **0.666667**; root entropy = **1.584963**.
- `min_samples_leaf=5` thường giới hạn cây về depth 3 và đạt test 94.7% —
  qui hoạch hóa giúp test accuracy tốt hơn cây mọc tự do.
- Trên dataset 2-feature này, `criterion="entropy"` cho kết quả **identical**
  với gini (cùng lựa chọn split).
- Cây không giới hạn depth vẫn dừng ở depth 5 / 7 lá (impurity không giảm
  thêm) — không phải depth vô hạn.

Mọi số liệu do `generate_solutions.py` tự chạy bằng scikit-learn trên máy
này; embedded tree traversal đã assert khớp `sklearn.predict` trên cả
17 model × 150 điểm. Các giá trị thuộc dataset và split cụ thể của bài —
không phải accuracy đảm bảo trên dataset khác.

## Bài học chính

1. **Cây quyết định học bằng cách tách dữ liệu thành từng ô** — mỗi node
   chọn feature + ngưỡng giảm Gini impurity nhiều nhất; lá trả về majority
   class, `predict_proba` = phân bố lớp trong lá.
2. **max_depth=2 đã đủ cho Iris 2-feature**: 96.4% train / 94.7% test —
   mô hình đơn giản nhất trong bảng lại generalize tốt nhất.
3. **Cây mọc tự do overfit**: train 99.1% nhưng test 92.1% — gap 7 điểm
   phần trăm. Qui hoạch bằng `max_depth`, `min_samples_leaf` thu hẹp gap này.

Tham khảo: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn,
Keras, and TensorFlow*, 3rd Edition, O'Reilly — chương Decision Trees.

Bước tiếp theo: **Lesson 6.2 — CART Training** (nghiên cứu chi tiết thuật
toán huấn luyện, tính toán chi phí và overfitting).
