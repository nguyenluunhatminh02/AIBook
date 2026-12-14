# Lesson 7.3 — Out-of-Bag Evaluation

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
**Out-of-Bag Evaluation**: mỗi mẫu được bỏ qua bởi ~36.8% estimator →
validation miễn phí, `oob_score_` ≈ test accuracy.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_3.html` | Trang học tương tác 5 khối, lab SVG line chart OOB/test |
| `generate_solutions.py` | Sweep n_estimators + noise levels, OOB vs test |
| `lesson_7_3_solutions.json` | Dữ liệu nhúng (7 dòng sweep, 4 dòng noise) |
| `outputs/lesson_7_3_metrics.csv` | Bảng OOB/test/train |
| `outputs/01_oob_vs_test.png` | OOB vs test theo n_estimators |
| `outputs/02_oob_convergence.png` | OOB vs test theo noise level |

## Setup & chạy

```bash
cd chapter7_3
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_3.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_moons(500, noise=0.30, seed=42)`, split 75/25 stratify (n_train=375).

- **Bootstrap ratio = 63.26%** (mỗi estimator thấy ~63% mẫu unique), OOB = 36.74%.

| n_estimators | OOB | Test | Train |
| --- | --- | --- | --- |
| 5 | 81.9% | 89.6% | 97.9% |
| 10 | 86.4% | 90.4% | 98.1% |
| 50 | 88.3% | 91.2% | 100% |
| 100 | **89.1%** | 91.2% | 100% |
| 500 | 88.5% | 91.2% | 100% |

- OOB≈ test (thấp hơn ~2 điểm vì mỗi estimator train trên 63% data).
- Theo noise: gap OOB−test = 0.0 / −0.3 / −2.1 / −3.5 điểm (noise 0.05→0.45).

## Bài học chính

1. **OOB = validation set miễn phí** — không cần `train_test_split` thêm.
2. OOB hơi biased thấp (estimator yếu hơn model cuối cùng).
3. Khớp test trong mọi noise level → tin cậy được.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Out-of-Bag Evaluation.
