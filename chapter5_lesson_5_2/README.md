# Lesson 5.2 — Hard Margin vs Soft Margin Classification

Bài thực hành Chapter 5, đi theo sách *Hands-On Machine Learning with
Scikit-Learn, Keras, and TensorFlow* (Aurélien Géron), phần **Soft Margin
Classification**. Trọng tâm: chứng minh hard margin **bất khả thi** trên dữ
liệu có điểm nhãn mâu thuẫn, rồi đo soft margin với các giá trị C khác nhau.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_5_2.html` | Trang học tương tác 5 khối (Theory → Assessment), đổi C quan sát margin |
| `lesson_5_2_hard_soft_margin.ipynb` | Notebook 9 code cells, học từng bước (khuyến nghị) |
| `lesson_5_2_hard_soft_margin.py` | Script chạy toàn bộ thí nghiệm một lần |
| `lesson_5_2_metrics.csv` | Bảng số liệu Experiment B (tự sinh khi chạy) |
| `lesson_5_2_solutions.json` | Nghiệm w/b/support vector + signed margins cho demo HTML |
| `lesson_5_2_dataset.png` | Biểu đồ bộ dữ liệu 61 điểm với cặp mâu thuẫn |

## Setup

```bash
cd chapter5_lesson_5_2

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Chạy

```bash
# Cách 1 (khuyến nghị): Notebook
jupyter lab lesson_5_2_hard_soft_margin.ipynb

# Cách 2: chạy hết một lần
python lesson_5_2_hard_soft_margin.py

# Cách 3: mở trang tương tác (trình duyệt, không cần server)
#   mở trực tiếp file interactive_lesson_5_2.html
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Hard Margin feasibility — cùng `x`, hai nhãn đối lập:

```
t=+1 requires  w*x + b >= 1
t=-1 requires  w*x + b <= -1
=> impossible: 1 <= w*x + b <= -1
Conclusion: hard margin is INFEASIBLE on this dataset.
```

Experiment B — 61 điểm (60 blobs + 1 bản sao nhãn mâu thuẫn):

| C | Margin violations | Misclassified | Support vectors | Train acc |
| --- | --- | --- | --- | --- |
| 0.01 | 33 | 1 | 34 | 0.9836 |
| 0.1 | 10 | 1 | 10 | 0.9836 |
| 1 | 4 | 1 | 6 | 0.9836 |
| 10 | 5 | 1 | 6 | 0.9836 |
| 100 | 5 | 1 | 6 | 0.9836 |

Experiment A — Iris (StandardScaler + LinearSVC(C=1, loss='hinge')):
train accuracy **0.9267**.

## Quy ước (thống nhất với bài 5.1)

- `SVC(kernel="linear")`, không scaling, `make_blobs(random_state=42)`
- Vi phạm margin: `y·f < 1 − tol`; phân sai: `y·f < −tol`; `tol = 1e-7`
- Điểm phân sai **luôn là** subset của điểm vi phạm margin
  (`y·f < 0` ⇒ `y·f < 1`) — hai khái niệm khác nhau, đừng đánh đồng

## Key takeaway

**Margin Violation ≠ Misclassification**: ở C=0.01 có 33 điểm vi phạm margin
nhưng chỉ 1 điểm phân sai — và điểm sai ấy là cặp mâu thuẫn, không C nào sửa
được, nên train accuracy bị chặn ở 60/61 = 0.9836.

Tham khảo: Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras,
and TensorFlow*, 3rd Edition, O'Reilly — chương về Support Vector Machines.
