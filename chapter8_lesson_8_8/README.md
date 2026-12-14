# Chapter 8 — Lesson 8.8: Review & Exercises

This package reviews Chapter 8, **Dimensionality Reduction**, in *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition*.

## What's included

- `lesson_8_8_chapter_review.ipynb` — bilingual notebook with answers to Exercises 1–8, an offline preview, and optional MNIST exercises 9–10.
- `lesson_8_8_chapter_review.py` — reusable CLI script for offline preview and MNIST exercises.
- `interactive_lesson_8_8.html` — offline interactive review and quiz.
- `lesson_8_8_solutions.json` — structured explanations for conceptual exercises.
- `outputs/` — reproducible offline preview plots and metrics using scikit-learn's `load_digits` dataset.

## Verified results
Running `python lesson_8_8_chapter_review.py --offline-demo` (seed 42, this machine, sklearn digits 1797×64):
**Offline preview** (NOT MNIST — just for pipeline testing):
- Samples: 1,797 · Original features: 64
- PCA 95% variance: **29 components** (actual retained variance: **95.49%**)
- t-SNE preview: 3.89s (after PCA pre-reduce to 30D)
- Random Forest test accuracy (75/25 stratified split):
  - Original features (64D): **96.00%** (fit 0.31s)
  - PCA 95% (29D): **97.33%** (fit 0.32s)

**Observation:** PCA slightly *improved* accuracy on this split — dimensionality reduction removed noise/overfitting. This is *one split, one seed*, not a universal guarantee.

**Conceptual exercises 1–8:** answers encoded in `lesson_8_8_solutions.json` and rendered in the interactive HTML. The interactive knowledge check has 8 MCQ questions covering motivations, curse of dimensionality, PCA reversibility, nonlinear data, variance thresholds, solver selection, evaluation metrics, and method chaining.

**MNIST exercises 9–10** (not run by default — require network download):
- Exercise 9: RF + SGD before/after PCA(95%) on 60k/10k MNIST split
- Exercise 10: t-SNE on first 5,000 MNIST images, optional method comparison

## Important dataset distinction

The offline preview uses `sklearn.datasets.load_digits` (1,797 images, 8×8 pixels, 64 features) so the main package can be tested without downloading data. **It is not MNIST and does not replace the book's Exercises 9–10.**

The exact book-style MNIST tasks fetch `mnist_784` from OpenML:

- Exercise 9: first 60,000 rows for training, next 10,000 for testing; compare Random Forest and SGDClassifier before/after PCA with 95% explained variance.
- Exercise 10: run t-SNE on the first 5,000 MNIST images, then compare with other methods such as PCA, LLE, or MDS.

The MNIST commands were not executed while preparing this package because they require a network download and can be computationally expensive. The offline preview was executed successfully.

## Setup (Linux)

```bash
unzip chapter8_lesson_8_8.zip
cd chapter8_lesson_8_8

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter lab lesson_8_8_chapter_review.ipynb
```

## Run the offline preview

```bash
python lesson_8_8_chapter_review.py --offline-demo
```

It creates/refreshes:

- `outputs/offline_digits_classifier_preview.csv`
- `outputs/offline_digits_pca_variance.png`
- `outputs/offline_digits_tsne.png`
- `offline_preview_summary.json`

Observed in the package build environment:

- 1,797 digits samples; 64 original features.
- PCA retained 95% variance using 29 components (actual retained variance about 95.49%).
- Random Forest test accuracy in this particular 75/25 split: 96.00% on original features and 97.33% after PCA.
- These are offline preview results, not the book's MNIST results and not universal performance guarantees.

## Exercise 9 — full MNIST classifier comparison

```bash
python lesson_8_8_chapter_review.py --mnist-classifiers
```

Optional quicker smoke test (not the complete book experiment):

```bash
python lesson_8_8_chapter_review.py --mnist-classifiers \
  --max-train-samples 10000 --rf-estimators 50
```

PCA is fitted only on the training split to avoid test leakage. Output is written to `outputs/exercise9_mnist_classifier_metrics.csv`.

## Exercise 10 — t-SNE on first 5,000 MNIST images

```bash
python lesson_8_8_chapter_review.py --mnist-tsne
```

The script uses all 784 pixel features from the first 5,000 images and writes `outputs/exercise10_mnist_tsne.png`.

Optional comparison of PCA, LLE, MDS, and t-SNE on a smaller MNIST subset:

```bash
python lesson_8_8_chapter_review.py --compare-mnist-methods --compare-samples 800
```

This comparison uses a common PCA pre-reduction to 50 dimensions for runtime practicality; it is a supplemental experiment rather than a verbatim recreation of Exercise 10.

## Evaluation reminders

- 95% explained variance is not 95% classification accuracy.
- Compare held-out accuracy and training time; do not assess solely by runtime.
- t-SNE is mainly for visualization. Its local neighborhoods are more meaningful than distances between separated clusters.
- Different dimensionality-reduction methods optimize different properties; there is no single universally best embedding.
