# Chapter 4 — Exercises: Answer Notes

These are original study notes based on the concepts and exercise prompts in Chapter 4. They are explanations, not copied official solution text.

1. **Millions of features:** Gradient Descent is generally a better fit than the Normal Equation/SVD because the latter become slow as the feature count grows. Use an appropriate scalable optimizer and feature preprocessing.
2. **Different feature scales:** Gradient Descent can converge very slowly or follow an elongated path when features have very different scales. Scale features (e.g., `StandardScaler`) using training data only.
3. **Logistic Regression local minimum:** The logistic-regression log-loss objective is convex for the standard linear model, so there are no suboptimal local minima; a suitable optimizer can reach the global optimum.
4. **Do all GD variants reach the same model?** They can approach the same optimum under suitable conditions. Batch GD follows a deterministic full gradient; SGD and Mini-batch GD have noisy updates and need a suitable learning-rate schedule to settle.
5. **Validation error consistently rises in Batch GD:** Likely learning rate is too high or the model begins to overfit; inspect the learning-rate scale and training/validation curves, reduce the rate or use early stopping as appropriate.
6. **Stop Mini-batch GD after one validation increase?** No. Mini-batch noise can make validation metrics fluctuate. Monitor over a patience window and restore the best checkpoint.
7. **Fastest approach near optimum / convergence:** SGD often reaches a good vicinity quickly because it updates frequently; Batch GD has a smooth deterministic path and can converge to the minimum. Decaying learning rates help SGD and Mini-batch GD converge.
8. **Large train/validation gap in Polynomial Regression:** High variance / overfitting. Reduce degree, add regularization (Ridge/Lasso/Elastic Net), or get more training data.
9. **Ridge train and validation errors both high and close:** High bias / underfitting is likely. Reduce `alpha` (weaken regularization) or use a more expressive model/features.
10. **Ridge vs Lasso vs Elastic Net:** Ridge shrinks all weights and is a strong default; Lasso can drive some weights to zero (feature selection); Elastic Net mixes L1 and L2 and is often more stable than Lasso with correlated features or when features outnumber samples.
11. **Outdoor/indoor and daytime/nighttime:** These are two independent binary attributes, so use two Logistic Regression classifiers (or a multilabel design), not one Softmax model with four mutually exclusive classes unless the task is explicitly defined as four exclusive combinations.
12. **NumPy Softmax + Batch GD + early stopping:** See `lessons/lesson_4_7_softmax_regression/lesson_4_7_softmax_regression.py`; it uses only NumPy for the Softmax optimization and uses validation loss to retain the best parameter matrix. Scikit-learn is used only as a comparison model and for data splitting/scaling/metrics.
