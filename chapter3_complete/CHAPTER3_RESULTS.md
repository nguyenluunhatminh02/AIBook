# Chapter 3 — Offline Run Results

These are smoke-test results from the bundled `sklearn.datasets.load_digits` dataset (1,797 8×8 images), **not** the book's MNIST 70,000-image dataset. Train/test split is stratified 75/25 with `random_state=42` unless noted.

## Lesson 3.1 — Binary 5 detector

- Train: 1,347 × 64; test: 450 × 64
- 3-fold CV accuracy: 0.9933, 0.9822, 0.9889 (mean 0.9881)
- Hold-out test accuracy: 0.9978

## Lesson 3.2 — Performance measures

- SGD 3-fold accuracy: 0.9866, 0.9733, 0.9844 (mean 0.9814)
- Dummy most-frequent 3-fold accuracy: 0.8998, 0.8998, 0.8976 (mean 0.8990)
- SGD out-of-fold precision: 0.9587; recall: 0.8529; F1: 0.9027; ROC AUC: 0.9969
- Random Forest out-of-fold ROC AUC: 0.9992
- Random Forest hold-out test ROC AUC: 0.9980

## Lesson 3.3 — Multiclass

- SGD 3-fold accuracy: 0.9488, 0.9421, 0.9532 (mean 0.9480)
- SGD hold-out test accuracy: 0.9467
- OvO LinearSVC (45 estimators): 0.9822 hold-out accuracy
- OvR LinearSVC (10 estimators): 0.9378 hold-out accuracy

## Lesson 3.4 — Multilabel and multioutput

- KNN multilabel macro F1: 0.9831; weighted F1: 0.9847
- ClassifierChain macro F1: 0.8828
- KNN multioutput denoising (1,200 training samples): pixel exact accuracy 0.5711; pixel MSE 5.5012

## Lesson 3.5 — Offline exercise preview

- KNN grid search on `load_digits`: best `n_neighbors=3`, `weights='distance'`; CV accuracy 0.9866; hold-out test accuracy 0.9844.
- One-pixel shift augmentation preview: baseline test accuracy 0.9844; augmented test accuracy 0.9844 on this particular offline split.

Metrics are intentionally recorded, not guaranteed. MNIST full-data exercises have separate commands and were not run as part of this offline smoke test.
