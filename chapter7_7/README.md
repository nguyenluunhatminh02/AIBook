# Lesson 7.7 — AdaBoost

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
**AdaBoost**: boosting tuần tự, tăng weight mẫu lỗi, decision stump
(depth=1) làm base learner.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_7.html` | Trang học tương tác 5 khối, lab chọn n_estimators + canvas grid |
| `lesson_7_7_adaboost.ipynb` | Notebook tái hiện 3 sweep + 2 biểu đồ, đối chiếu JSON |
| `generate_solutions.py` | Sweep n_estimators / learning_rate / base depth + grids |
| `lesson_7_7_solutions.json` | Dữ liệu nhúng (3 sweeps, 3 grids, points) |
| `outputs/lesson_7_7_metrics.csv` | Bảng accuracy |
| `outputs/01_adaboost_n_estimators.png` | Effect của n_estimators |
| `outputs/02_learning_rate_effect.png` | Effect của learning_rate |

## Setup & chạy

```bash
cd chapter7_7
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_7.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_moons(500, noise=0.30, seed=42)`, split 75/25 stratify, base = decision stump.

**n_estimators sweep** (lr=1.0): 5→84.8%, 10→87.2%, **20→90.4%**, 50→88.8%, 100→90.4%, 200→88.8%, 500→89.6%.
- Test dao động ~90%, KHÔNG tăng monotonic — quá nhiều stump overfit.

**learning_rate sweep** (n=100): 0.01→80.0%, 0.1→84.0%, 0.5→88.8%, **1.0→90.4%**, 2.0→77.6%, 5.0→79.2%.
- BEST lr=1.0; lr≥2 tệ (77.6%/79.2%) — step quá lớn.

**Base depth sweep** (n=50, lr=1.0): depth1→88.8%, **depth2→91.2%**, depth3→88.8%, depth5→90.4%, None→91.2%.
- depth=2 test cao nhất 91.2%; deeper base → train 100% (overfit từng stump).

## Bài học chính

1. **Boosting**: train tuần tự, mẫu lỗi được weight cao hơn ở iteration sau.
2. **Learning rate**: quá cao → overshoot (77.6%); quá thấp → cần nhiều cây hơn.
3. **Base learner yếu** (stump) là đặc trưng của AdaBoost — ensemble mạnh từ mô hình đơn giản.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — AdaBoost.
