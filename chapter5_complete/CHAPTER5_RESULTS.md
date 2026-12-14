# Chapter 5 — Validation and Experiment Results

## Environment

The offline experiments were run with Python 3.13, scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, and Matplotlib 3.10.8. Results are specific to this environment and fixed random seeds.

## Validation summary

- 6/6 Python lesson scripts executed successfully through `run_all_offline.py`.
- 6/6 Jupyter notebooks were executed; no code-cell errors were found.
- All Python lesson scripts passed `py_compile`.
- Notebook files passed nbformat validation.
- California Housing Exercise 11 was not run because it requires downloading the dataset; its command is documented.

## Key offline results

### Lesson 5.1 — Iris

- Binary target: Iris virginica vs. non-virginica.
- Training accuracy: **0.9600**.
- The pipeline scales the two petal features before fitting LinearSVC.

### Lesson 5.2 — Hard and soft margins

- Clean synthetic dataset: hard-margin feasibility check returned **True**.
- Dataset with a duplicate feature vector carrying the opposite label: hard-margin feasibility returned **False**.
- For the contradictory 61-point set, the observed margin violations/support vectors were:

| C | Training accuracy | Margin violations | Misclassified | Support vectors |
|---:|---:|---:|---:|---:|
| 0.01 | 98.36% | 60 | 1 | 60 |
| 0.1 | 98.36% | 21 | 1 | 22 |
| 1 | 98.36% | 7 | 1 | 8 |
| 10 | 98.36% | 4 | 1 | 7 |
| 100 | 98.36% | 4 | 1 | 7 |

A margin violation is defined by signed margin < 1; misclassification is signed margin < 0. These are different conditions.

### Lesson 5.3 — Nonlinear classification

On a fixed 600-sample noisy moons dataset, test accuracies were:

| Model | Test accuracy |
|---|---:|
| Linear SVC | 86.67% |
| Polynomial kernel (degree 3) | 93.33% |
| RBF, C=1, gamma=0.1 | 87.33% |
| RBF, C=10, gamma=1 | 94.67% |
| Explicit polynomial features + linear SVC | 92.67% |
| RBF similarity features + linear SVC | 94.67% |

These values are educational measurements for the generated dataset, not universal model rankings.

### Lesson 5.4 — Regression

| Model | Test MAE | Test RMSE |
|---|---:|---:|
| LinearSVR, C=1, epsilon=0.5 | 0.4651 | 0.5693 |
| Polynomial SVR, C=0.01 | 0.3215 | 0.4078 |
| Polynomial SVR, C=0.1 | 0.2865 | 0.3427 |
| Polynomial SVR, C=10 | 0.2829 | 0.3354 |

### Lesson 5.5 — Dual optimization

SciPy SLSQP solved the soft-margin dual QP and the reconstructed primal objective matched the dual objective to approximately **1.42 × 10⁻¹⁴**. The dual weight vector differed from scikit-learn's linear SVC by approximately **3.19 × 10⁻⁸**; the intercept difference was approximately **5.33 × 10⁻⁹**. Training accuracy was 100% on this small separable dataset.

### Lesson 5.6 — Practical exercises

- Exercise 9: LinearSVC, linear SVC, and hinge-loss SGDClassifier each achieved 100% test accuracy on the deliberately linearly separable synthetic dataset; their predictions agreed on all test samples.
- Exercise 10: One-vs-Rest scaled LinearSVC on Wine achieved **97.78%** test accuracy for the fixed stratified split.
- Exercise 11: not run in this offline validation; requires `fetch_california_housing()` and Internet access.

## Output files

- `outputs/01_linear_svm_iris.png`
- `outputs/02_hard_margin_infeasible.png`
- `outputs/03_soft_margin_C_effect.png`
- `outputs/04_nonlinear_kernel_boundaries.png`
- `outputs/05_rbf_gamma_sensitivity.png`
- `outputs/06_linear_svr.png`
- `outputs/07_polynomial_svr_regularization.png`
- `outputs/08_dual_svm_support_vectors.png`
- CSV metrics and prediction files for all offline experiments.
