# Lesson 7.4 — Random Subspaces & Patches

Bài thực hành Chapter 7 theo sách *Hands-On Machine Learning*, phần
**Random Subspaces / Random Patches**: diversity đến từ việc sample cả
FEATURE (`max_features`) chứ không chỉ sample mẫu — 2 chiều ngẫu nhiên
trong bagging.

## Files

| File | Mô tả |
| --- | --- |
| `interactive_lesson_7_4.html` | Trang học tương tác 5 khối, lab bar/line chart SVG |
| `lesson_7_4_random_subspaces_patches.ipynb` | Notebook tái hiện experiment: 6 config + sweep max_features + đối chiếu JSON |
| `generate_solutions.py` | 6 config bagging/subspace/patches + max_features sweep |
| `lesson_7_4_solutions.json` | Dữ liệu nhúng (comparison 6 dòng, sweep 10 dòng) |
| `outputs/lesson_7_4_metrics.csv` | Bảng accuracy |
| `outputs/01_subspaces_patches.png` | So sánh 6 config |
| `outputs/02_max_features_effect.png` | Effect của max_features |

## Setup & chạy

```bash
cd chapter7_4
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
# mở interactive_lesson_7_4.html trong trình duyệt
```

## Kết quả chính (đã tự chạy xác minh, scikit-learn)

Dataset: **breast_cancer** (569 mẫu, 30 features), split 75/25 stratify, n_estimators=50.

| Config | Train | Test |
| --- | --- | --- |
| bagging_full | 100% | 95.1% |
| **subspace_0.5** | 100% | **95.8%** |
| **subspace_0.25** | 100% | **95.8%** |
| pasting_full | 100% | 95.1% |
| **patches_0.5** | 100% | **95.8%** |
| **patches_0.25** | 100% | **95.8%** |

- `max_features<1.0` (0.5/0.25) cho test **95.8%** > full features **95.1%**.
- Sweep 0.1→1.0 gần phẳng (95.1–95.8%) — effect nhỏ nhưng consistent: sample feature ngẫu nhiên tăng diversity.

## Bài học chính

1. **Random Subspace**: sample FEATURE (không sample mẫu) → thêm 1 chiều ngẫu nhiên.
2. **Random Patch**: sample cả mẫu + feature (2 chiều ngẫu nhiên cùng lúc).
3. Trong sklearn, `BaggingClassifier(max_features=...)` = subspace/patches tự động.

Tham khảo: Géron, *Hands-On ML*, Ch.7 — Random Subspaces & Random Patches.
