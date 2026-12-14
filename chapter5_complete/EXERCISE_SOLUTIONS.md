# Chapter 5 — Exercise Solutions (explanatory notes)

These are concise explanations for the 11 end-of-chapter exercises in the uploaded 3rd-edition PDF. Code for practical Exercises 9–11 is in `lessons/lesson_5_6_exercises.py`.

1. **Fundamental idea:** find a decision boundary with the largest possible margin between classes, while controlling margin violations through regularization.
2. **Support vector:** a training instance that determines or supports the margin/decision boundary. In the dual formulation, it has a nonzero Lagrange multiplier.
3. **Feature scaling:** SVM margins and distances depend on feature magnitudes. Features on larger numeric scales can dominate geometry; scale numeric inputs (often with `StandardScaler` in a pipeline).
4. **Confidence vs. probability:** `decision_function()` provides signed confidence scores. `SVC(probability=True)` estimates calibrated probabilities (historically using an internal cross-validation calibration step); probabilities are not the same thing as the raw decision score and add computational cost.
5. **Choosing LinearSVC, SVC, or SGDClassifier:** use `LinearSVC` for efficient linear classification on many small/medium or high-dimensional datasets; use `SVC` when a kernel is useful and the training set is not too large; use `SGDClassifier` for very large/out-of-core or incremental linear learning. Scale features for all three.
6. **RBF underfitting:** increase `gamma` to make each sample's influence narrower and allow a more flexible boundary; increase `C` to penalize training margin violations more strongly. Tune with validation/CV, as excessive increases can overfit.
7. **Epsilon-insensitive:** in SVR, errors within an epsilon-wide tube incur zero epsilon-insensitive loss; only the excess beyond epsilon is penalized.
8. **Kernel trick:** compute inner products in an implicit transformed feature space without explicitly constructing the potentially enormous transformed feature vectors.
9. **Compare linear classifiers:** train `LinearSVC`, `SVC(kernel="linear")`, and `SGDClassifier(loss="hinge")` on the same linearly separable data. Their solutions should be broadly similar, not numerically identical, because objectives, solvers, tolerances, and regularization differ. Run `python lessons/lesson_5_6_exercises.py`.
10. **Wine classification:** the Wine dataset has three cultivator classes. The exercise asks for One-vs-All; the package implements `OneVsRestClassifier` around a scaled linear SVM and reports test accuracy. Results depend on the split and solver version.
11. **California Housing SVR:** compare linear and RBF SVR, tune `C`, `gamma`, and `epsilon` using a small subset and 3-fold CV because kernel SVMs scale poorly with sample count. Run with `--california`; the package uses up to 2,000 samples for tuning and up to 5,000 for final fitting.
