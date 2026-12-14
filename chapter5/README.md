# Chapter 5 — SVM Lessons 5.1–5.2 (source folder)

Bilingual lesson materials based on Chapter 5 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

> **Note:** Lesson 5.2 has a canonical home in `../chapter5_lesson_5_2/` (template HTML, notebook, metrics CSV, solutions JSON). This folder keeps the original/legacy sources plus the current template lesson 5.1.

## Topics

1. Linear SVM intuition — maximum margin, hyperplane, decision function.
2. Support vectors: what they are and why only they define the boundary.
3. Margin formula `2/‖w‖` — verify by hand from sklearn's `w`, `b`.
4. Regularization parameter C — sweep from 0.01 to 100, observe margin vs violations.
5. Margin violation vs misclassification — a point can violate the margin yet still be classified correctly.
6. Hard margin vs soft margin — hard margin is infeasible when one coordinate carries two opposite labels (canonical 5.2).

## Files

| File | Status | Description |
| --- | --- | --- |
| `interactive_lesson_5_1.html` | **current** (~80KB) | Lesson 5.1 in the 5-block template: Theory → Implementation → Experiment → Engineering → Assessment. Margin explorer lab: C slider (11 real sklearn solutions) + drag test points, C sweep table, 3 sample points, Socratic checks. |
| `interactive_lesson_5_2.html` | **legacy** (~17KB) | Old non-template Lesson 5.2 page (Hard Margin vs Soft Margin). Superseded — use `../chapter5_lesson_5_2/interactive_lesson_5_2.html`. |
| `lesson_5_1_svm_intuition.html` | **legacy** (~152KB) | Standalone demo page for SVM intuition (pre-template). |
| `lesson_5_1_svm_intuition.py` | **legacy script** | Minimal runnable demo: `make_blobs` 60 points → `SVC(kernel="linear", C=10)` → prints support vectors and decision scores, saves `svm_intuition_plot.png`. |
| `lesson_5_2_hard_soft_margin.py` | **legacy script** | Earlier version of the hard/soft-margin experiment (linprog feasibility + C sweep + Iris example). Canonical version lives in `../chapter5_lesson_5_2/`. |
| `svm_intuition_plot.png` | **artifact** | Decision boundary / margin / support-vector figure produced by `lesson_5_1_svm_intuition.py`. |

## Run on Linux

```bash
cd chapter5

# Interactive lesson 5.1 — open directly in a browser (no server needed)
#   interactive_lesson_5_1.html

# Optional: run the legacy scripts
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib scikit-learn   # lesson_5_1_svm_intuition.py
pip install scipy pandas                    # lesson_5_2_hard_soft_margin.py

python lesson_5_1_svm_intuition.py          # regenerates svm_intuition_plot.png
python lesson_5_2_hard_soft_margin.py       # writes outputs/ (figures + soft_margin_metrics.csv)
```

`interactive_lesson_5_1.html` visualizes precomputed sklearn results embedded in the page; it does not fit models in JavaScript.

## Verified results

Stated by `interactive_lesson_5_1.html` (scikit-learn 1.9.0, `make_blobs(60, centers=[(-2,0),(2,0)], std=0.7, seed=42)`):

**[5.1] Baseline — `SVC(kernel="linear", C=10)`:**
- 2 support vectors, `b = 0.648`, `‖w‖ = 1.884`
- margin `2/‖w‖ = 2/1.884 ≈ 1.06`
- training accuracy 1.000 on all 60 points

**[5.1] C sweep** (same data, only C changes):

| C | Support vectors | Margin violations | Misclassified | Train acc | Margin |
| --- | --- | --- | --- | --- | --- |
| 0.01 | 32 | 30 | 0 | 1.000 | 4.16 |
| 0.1 | 8 | 7 | 0 | 1.000 | 2.64 |
| 1 | 4 | 2 | 0 | 1.000 | 1.64 |
| 10 | 2 | 0 | 0 | 1.000 | 1.06 |
| 100 | 2 | 0 | 0 | 1.000 | 1.06 |

- Margin narrows 4.16 → 1.06 and SV count drops 32 → 2 as C grows; misclassified stays 0 throughout.
- From C=2 onward, (w, b, margin) are stable — the hard-margin geometry limit is reached.

**[5.1] Three sample points at C=10:**

| Point | Decision score | Prediction | Distance |
| --- | --- | --- | --- |
| (-2.0, -0.2) | -3.132 | class 0 | 1.66 |
| (2.0, 0.2) | +4.428 | class 1 | 2.35 |
| (0.0, 0.0) | +0.648 | class 1 | 0.34 |

**Key observations:**
- C=0.01 có 30 điểm vi phạm margin nhưng 0 điểm phân sai — violation ≠ misclassification.
- C lớn ép margin hẹp lại (4.16 → 1.06) để phạt vi phạm nặng hơn; C=10 là "kỷ luật" 2 SV, 0 vi phạm.
- Margin 2/‖w‖ = 2/1.884 ≈ 1.06 khớp khoảng cách từ 2 support vector tới đường biên.

**[5.2] (canonical, see `../chapter5_lesson_5_2/`):** hard margin is infeasible when one coordinate carries two opposite labels (`1 ≤ w·x + b ≤ -1` is impossible); soft margin at C=0.01 gives 33 violations / 1 misclassified / train acc 0.9836 — full table in that folder's README.

## Important interpretation notes

- **Decision score is not a probability**: its sign picks the side of the boundary; magnitude relates to distance from it.
- **Only support vectors matter**: points strictly inside the margin or correctly outside do not change the boundary — removing them would leave (w, b) identical.
- **C trades margin width for violation tolerance**: small C = wide margin, many violations; large C = narrow margin, few violations. Neither guarantees zero misclassification on unseen data — train accuracy 1.000 on 60 points says nothing about new points.
- **Hard margin is a special case**: it only exists when the data is perfectly linearly separable; real data (label conflicts, overlap) requires soft margin.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 5, sections "Linear SVM Classification" and "Soft Margin Classification".
