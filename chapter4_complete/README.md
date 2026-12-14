# Chapter 4 — Training Models: Complete Code Companion

This package covers the full Chapter 4 learning path from *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition*.
It contains original runnable examples aligned to the chapter's concepts and examples; it does not reproduce the book's copyrighted code verbatim.

## Lessons

| Lesson | Topic | Main files |
|---|---|---|
| 4.1 | Linear Regression, MSE, Normal Equation, SVD/pseudoinverse | `lessons/lesson_4_1/` |
| 4.2 | Batch, Stochastic, Mini-batch Gradient Descent | `lessons/lesson_4_2_gradient_descent/` |
| 4.3 | Polynomial Regression and learning curves | `lessons/lesson_4_3_polynomial_learning_curves/` |
| 4.4 | Ridge, Lasso, Elastic Net | `lessons/lesson_4_4_regularization/` |
| 4.5 | Early stopping and bias–variance | `lessons/lesson_4_5_early_stopping_bias_variance/` |
| 4.6 | Logistic Regression | `lessons/lesson_4_6_logistic_regression/` |
| 4.7 | Softmax Regression; NumPy Batch GD + early stopping | `lessons/lesson_4_7_softmax_regression/` |

Every lesson has a `.py` script and `.ipynb` notebook. Lesson 4.1 retains its separately tested interactive HTML lab. There is also a chapter overview HTML file.

## Run on Linux

```bash
unzip chapter4_complete.zip
cd chapter4_complete
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run one lesson directly:

```bash
python lessons/lesson_4_2_gradient_descent/lesson_4_2_gradient_descent.py
python lessons/lesson_4_3_polynomial_learning_curves/lesson_4_3_polynomial_learning_curves.py
python lessons/lesson_4_4_regularization/lesson_4_4_regularization.py
python lessons/lesson_4_5_early_stopping_bias_variance/lesson_4_5_early_stopping_bias_variance.py
python lessons/lesson_4_6_logistic_regression/lesson_4_6_logistic_regression.py
python lessons/lesson_4_7_softmax_regression/lesson_4_7_softmax_regression.py
```

Lesson 4.1:

```bash
python lessons/lesson_4_1/lesson_4_1_linear_regression.py
```

## Outputs

All new lesson outputs are saved under `outputs/lesson_4_x/`, including plots, CSV metrics, and JSON summaries. Lesson 4.1 saves its outputs inside `lessons/lesson_4_1/outputs/`.

## Data and reproducibility

Lessons 4.1–4.5 use deterministic synthetic regression data with fixed seeds. Lessons 4.6–4.7 use scikit-learn's Iris dataset bundled locally with scikit-learn, so no external data download is required. Small numerical differences may occur across library versions.

## Notes on numerical practice

- The Normal Equation is shown for understanding; the code also demonstrates `solve`, `lstsq`, and pseudoinverse alternatives.
- Fit scalers on training data only, then transform validation/test data.
- Use the validation set for early stopping and keep the test set untouched until final evaluation.
- `C` in scikit-learn LogisticRegression is inverse regularization strength: smaller `C` means stronger regularization.
- The NumPy Softmax lab uses a numerically stable softmax by subtracting each row's maximum logit.

## Exercises

See `EXERCISE_SOLUTIONS.md` for study notes to Exercises 1–12. Exercise 12's NumPy Softmax implementation is in Lesson 4.7.
