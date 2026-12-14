# Lesson 9.8 — Active Learning với Uncertainty Sampling

Bilingual, runnable lesson based on Chapter 9 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Active learning vòng lặp: fit → query → oracle → fit.
2. Pool-based setting — pool 1297 mẫu chưa gán, ngân sách 200 nhãn.
3. Least-confidence sampling — x* = argmin max_c P(c|x).
4. Batch acquisition 25 mẫu/vòng bằng np.argpartition.
5. So sánh với random sampling baseline (cùng initial set, cùng seed split).
6. Mean confidence của batch vừa hỏi — bằng chứng uncertainty hỏi đúng ranh giới quyết định.

## Files

- `interactive_lesson_9_8.html` — browser lab: vòng lặp, bảng so sánh 7 vòng, quiz Socratic.
- `generate_solutions.py` — script sinh toàn bộ dữ liệu (2 chiến lược × 7 vòng).
- `lesson_9_8_solutions.json` — payload JSON cho HTML lab.
- `lesson_9_8_active_learning.ipynb` — notebook reproduce experiment + verify JSON.
- `outputs/active_learning_curve.png` — accuracy vs labeled-count (2 đường).
- `outputs/active_learning_rounds.csv` — bảng 7 vòng cả hai chiến lược.
- `outputs/notebook_learning_curve.png` — plot sinh từ notebook.
- `requirements.txt` — dependencies.

## Run on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_solutions.py
```

Open `interactive_lesson_9_8.html` in a browser. It visualizes precomputed results; it does not fit models in JavaScript.

Notebook:

```bash
jupyter notebook lesson_9_8_active_learning.ipynb
```

## Verified results

Running `python generate_solutions.py` (seed 42, this machine, sklearn digits):

**Dataset**: X shape (1797, 64) → train 1347 / test 450 (75/25 stratify), 10 classes, classifier `LogisticRegression(max_iter=5000, solver=lbfgs)`.

**Setup**: initial_labeled=50, batch_size=25, rounds=6 → 200 nhãn cuối; uncertainty_seed=43, random_seed=44.

**Uncertainty sampling** (test accuracy theo round):

| Round | Labeled | Accuracy |
|------:|--------:|---------:|
| 0 | 50 | 0.7133 |
| 1 | 75 | 0.8422 |
| 2 | 100 | 0.9089 |
| 3 | 125 | 0.9222 |
| 4 | 150 | 0.9244 |
| 5 | 175 | 0.9356 |
| 6 | 200 | 0.9556 |

**Random sampling** (baseline, cùng 50 nhãn đầu):

| Round | Labeled | Accuracy |
|------:|--------:|---------:|
| 0 | 50 | 0.7133 |
| 1 | 75 | 0.8311 |
| 2 | 100 | 0.8622 |
| 3 | 125 | 0.8578 |
| 4 | 150 | 0.9089 |
| 5 | 175 | 0.9067 |
| 6 | 200 | 0.9133 |

**Final comparison**: uncertainty **0.9556** vs random **0.9133** → delta **+0.0423** (+4.23 điểm %).

**Mean confidence batch vừa hỏi** (round 0→5):

- Uncertainty: 0.3617 → 0.3982 → 0.4373 → 0.4599 → 0.4996 → 0.5278
- Random: 0.9141 → 0.9264 → 0.9410 → 0.8932 → 0.9776 → 0.8822

## Important interpretation notes

- **Cùng 50 nhãn đầu → 0.7133 giống hệt**: round 0 dùng chung initial set, mọi khác biệt về sau đến từ chiến lược query.
- **Uncertainty hỏi đúng vùng ranh giới**: batch confidence 0.36–0.53 (mô hình băn khoăn) vs random 0.88–0.98 (mô hình đã chắc → nhãn gần như thừa).
- **Random có vòng đi ngang/sụt**: round 2→3 0.8622 → 0.8578, trong khi cùng 125 nhãn uncertainty đạt 0.9222.
- **Không có gì miễn phí**: uncertainty không phải lúc nào cũng thắng — một run seed là minh họa, không phải guarantee.
- **Test set cô lập tuyệt đối**: chỉ dùng để theo dõi accuracy, không tham gia query hay training; nhãn pool chỉ "mở" khi mẫu được query (oracle mô phỏng).

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 9, sections "Semi-Supervised Learning" and "Active Learning".
