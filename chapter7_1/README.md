# Lesson 7.1 — Voting Classifiers

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning* (Aurélien Géron),
phần **Voting Classifiers**: ensemble hard voting (phiếu đa số) vs soft voting
(trung bình xác suất) trên 4 mô hình cơ sở.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_1.html` | Trang học tương tác 5 khối, lab chọn mô hình + canvas grid |
| `lesson_7_1_voting_classifiers.ipynb` | Notebook tái lập experiment (12 cells: theory + code + checklist) |
| `generate_solutions.py` | Train 4 base + hard/soft voting, sinh decision grids |
| `lesson_7_1_solutions.json` | Dữ liệu nhúng (6 grids 120×120, comparison, demo proba) |
| `outputs/lesson_7_1_metrics.csv` | Bảng accuracy hold-out |
| `outputs/01_voting_comparison.png` | Bar chart train/test 6 mô hình |
| `outputs/02_hard_vs_soft.png` | Decision regions hard vs soft voting |

## Setup & chạy

```bash
cd chapter7_1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_1.html trong trình duyệt
pip install notebook   # requirements.txt không gồm jupyter
jupyter notebook lesson_7_1_voting_classifiers.ipynb   # hoặc chạy trong VS Code / Colab
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: `make_moons(300, noise=0.20, seed=42)`, split 75/25 stratify.

| Model | Train | Test |
| --- | --- | --- |
| log_reg | 88.4% | 85.3% |
| **svc (RBF)** | 95.6% | **97.3%** |
| rf | 100% | 96.0% |
| gnb | 86.7% | 82.7% |
| hard_voting | 92.4% | 96.0% |
| soft_voting | 96.4% | 89.3% |

- **Soft voting THẤP hơn hard voting** (89.3% vs 96.0%) — trung bình xác suất
  từ base poorly calibrated (đặc biệt SVC) có thể làm hỏng ensemble.
- Best single: SVC 97.3%. Ensemble không tự động thắng mô hình tốt nhất.

## Bài học chính

1. **Hard voting**: phiếu đa số từ các classifier — đơn giản, robust với
   probability sai.
2. **Soft voting**: trung bình `predict_proba` — mạnh KHI base calibrated.
3. **Không có gì miễn phí**: ensemble chỉ thắng khi base diverse + calibrated.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Voting Classifiers.
