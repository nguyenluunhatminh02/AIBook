# Chapter 4 — Example Run Results

All figures below are from the fixed-seed examples in this package. They are demonstration results, not claims of universal model performance.

| Lesson | Experiment | Example result |
|---|---|---|
| 4.1 | Normal Equation on synthetic linear data | intercept ≈ 4.2151; weight ≈ 2.7701; training MSE ≈ 0.8066 |
| 4.2 | Batch / SGD / Mini-batch GD | All three approach the least-squares solution; exact run metrics are in `outputs/lesson_4_2/gradient_descent_comparison.csv` |
| 4.3 | Polynomial degrees 1, 2, 10 | Test RMSE ≈ 1.9773, 0.7941, 1.0232 respectively |
| 4.4 | Linear / Ridge / Lasso / Elastic Net | Train/test RMSE and coefficients are in `outputs/lesson_4_4/` |
| 4.5 | High-degree SGD with validation checkpointing | Best checkpoint at epoch 276 in the fixed run; see `outputs/lesson_4_5/summary.json` |
| 4.6 | Binary Iris Logistic Regression | Test accuracy ≈ 97.37% on the held-out split |
| 4.7 | NumPy Softmax vs scikit-learn on Iris | Both reached ≈ 93.33% test accuracy on the held-out split |

For complete metrics, use the CSV and JSON files under `outputs/` and each lesson folder.
