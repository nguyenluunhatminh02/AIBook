# Chapter 5 — Support Vector Machines (Complete Code Package)

Bilingual learning package aligned with *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition*, Chapter 5. The code is independently written to reproduce the chapter concepts and experiments; it is not a verbatim copy of the book's copyrighted notebooks.

## Contents

- `CHAPTER5_THEORY.md`: bilingual formula reference for margins, hinge loss, primal/dual optimization, kernels, SVR, and estimator selection.
- `EXERCISE_SOLUTIONS.md`: explanatory answers to all 11 end-of-chapter exercises.
- `CHAPTER5_RESULTS.md`: actual offline experiment metrics and validation summary.
- `interactive_chapter5_overview.html`: chapter progress and gamma intuition.
- Each notebook also has an `_executed.ipynb` copy showing the tested cell outputs.

| Lesson | Topic | Script | Notebook |
|---|---|---|---|
| 5.1 | Linear SVM Classification, Iris, feature scaling, support vectors | `lessons/lesson_5_1_linear_svm.py` | `notebooks/lesson_5_1_linear_svm.ipynb` |
| 5.2 | Hard Margin vs Soft Margin, C, margin violations | `lessons/lesson_5_2_hard_soft_margin.py` | `notebooks/lesson_5_2_hard_soft_margin.ipynb` |
| 5.3 | Nonlinear SVM, polynomial features/kernel, RBF similarity features/kernel, gamma | `lessons/lesson_5_3_nonlinear_svm.py` | `notebooks/lesson_5_3_nonlinear_svm.ipynb` |
| 5.4 | LinearSVR, SVR, epsilon-insensitive loss | `lessons/lesson_5_4_svm_regression.py` | `notebooks/lesson_5_4_svm_regression.ipynb` |
| 5.5 | Under the Hood: primal/dual, alpha, support vectors, kernel trick | `lessons/lesson_5_5_under_the_hood.py` | `notebooks/lesson_5_5_under_the_hood.ipynb` |
| 5.6 | Chapter exercises 9–11 | `lessons/lesson_5_6_exercises.py` | `notebooks/lesson_5_6_exercises.ipynb` |

## Installation (Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Run all offline experiments

```bash
python run_all_offline.py
```

The default runner uses generated datasets plus scikit-learn's built-in Iris and Wine datasets. It does not need a dataset download.

## Run one lesson

```bash
python lessons/lesson_5_1_linear_svm.py
python lessons/lesson_5_2_hard_soft_margin.py
python lessons/lesson_5_3_nonlinear_svm.py
python lessons/lesson_5_4_svm_regression.py
python lessons/lesson_5_5_under_the_hood.py
python lessons/lesson_5_6_exercises.py
```

Open the notebooks: `jupyter lab`. Run each notebook cell from top to bottom. The corresponding `_executed.ipynb` files contain the outputs from the validation run.

## Exercise 11 — California Housing SVR (Internet required)

The chapter recommends limiting the SVR tuning subset because kernelized SVMs become slow as sample count grows. Fetch the dataset and run a bounded randomized search: 

```bash
python lessons/lesson_5_6_exercises.py --california --max-train-samples 2000 --n-iter 8
```

The randomized search compares linear and RBF kernels with 3-fold CV on up to 2,000 training samples, then evaluates the selected model after fitting on up to 5,000 training samples. You may increase these values, but runtime can grow substantially.

## Important implementation notes

- `LinearSVC` is a fast linear classifier but does not expose `support_vectors_`; use `SVC(kernel="linear")` when you need the actual support-vector indices.
- In binary SVMs, `decision_function()` returns signed confidence scores. `SVC(probability=True)` can estimate probabilities via internal calibration, at additional computational cost.
- A margin violation (`y * f(x) < 1`) is not necessarily a misclassification (`y * f(x) < 0`).
- `C` trades off margin width/regularization against training margin violations. Smaller C means stronger regularization.
- For the RBF kernel, larger `gamma` makes each sample's influence narrower and the boundary more irregular; larger `C` penalizes margin violations more. Both can increase overfitting.
- `LinearSVR` scales better with sample count than kernelized `SVR`.
- The SLSQP dual solver in Lesson 5.5 is a small educational QP implementation. It is for understanding and validation, not a replacement for optimized production solvers.

## Outputs

Plots and CSV metrics are saved under `outputs/`. Results are deterministic for the fixed random seeds, but small numerical differences may occur across library versions and platforms.
