# Lesson 8.3 — Choosing the Right Number of Dimensions & PCA for Compression

Bilingual, runnable lesson based on Chapter 8 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)*.

## Topics

1. Cumulative explained variance and choosing the smallest component count that reaches a target such as 95%.
2. The cumulative-variance curve and its elbow.
3. `PCA(n_components=0.95)` and the `n_components_` attribute.
4. PCA as compression: fewer feature values per sample.
5. Reconstruction with `inverse_transform()` and reconstruction MSE.
6. Tuning PCA dimensionality as part of a supervised pipeline using cross-validation.
7. Optional reproduction of the book's MNIST example (784 features → 154 components at 95% variance in the book's example).

## Files

- `lesson_8_3_pca_dimension_selection.ipynb` — step-by-step bilingual notebook (recommended).
- `lesson_8_3_pca_compression.py` — offline experiments; creates plots, CSV files, and JSON.
- `interactive_lesson_8_3.html` — browser lab with a component slider and live image reconstruction from precomputed PCA results.
- `lesson_8_3_solutions.json` — fitted PCA basis, scores, and explained-variance data used by the HTML lab.
- `outputs/*.png` — generated plots.
- `outputs/*.csv` — variance selection and reconstruction metrics.
- `requirements.txt` — dependencies.

## Dataset and reproducibility

The default lesson is fully offline. It uses Scikit-Learn's built-in `load_digits()` dataset: 1,797 samples, 8×8 grayscale digit images, and 64 features per image. It uses a stratified 75/25 train/test split (`random_state=42`). PCA is fitted on the training set only; test examples are transformed and reconstructed afterward.

The 95% component count and reconstruction error in this offline experiment are specific to `load_digits()`. They are **not** the values from the book's MNIST example.

The book's example uses MNIST with 60,000 training and 10,000 test samples, 784 features per image, and reports 154 components to preserve 95% of the training variance. The optional `--mnist` script mode downloads MNIST from OpenML and runs that workflow; an internet connection is required, and fitting PCA on 60,000 images may take substantial time and memory.

## Setup on Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
# Recommended: run notebook cell by cell
jupyter lab lesson_8_3_pca_dimension_selection.ipynb

# Run offline experiments and generate plots/CSV/JSON
python lesson_8_3_pca_compression.py

# Optional: download MNIST from OpenML and run the book-aligned example
python lesson_8_3_pca_compression.py --mnist
```

Open `interactive_lesson_8_3.html` directly in a browser. The page visualizes PCA results computed by Python; it does not fit a PCA model in JavaScript. The browser uses the serialized component vectors and scores to reconstruct one 8×8 test image as the slider changes.

## Verified results

Running `python lesson_8_3_pca_compression.py` (seed 42, offline `load_digits`, this machine):

**Dimension selection** (fit PCA on the 75% train split):

| Target variance | Selected d | Actual cumulative | Feature ratio |
| --- | --- | --- | --- |
| 80% | 13 | 80.3198% | 20.3% |
| 90% | 21 | 90.3177% | 32.8% |
| 95% | 29 | 95.4944% | 45.3% |
| 99% | 41 | 99.0268% | 64.1% |

`PCA(n_components=0.95)` independently selects **29** components (matches the argmax rule). Test reconstruction MSE at 95%: **0.897382**.

**Reconstruction on the held-out test set** (MSE): d=1 → 16.073074, d=5 → 8.797600, d=20 → 2.079223, d=29 → 0.897382, d=64 → 0.000000.

The optional `--mnist` mode (network required) reproduces the book's MNIST example; it is not run by default. These offline numbers are specific to `load_digits`, not the book's MNIST values (784 → 154).

## Important interpretation notes

- The cumulative explained variance is the sum of the explained-variance ratios of the retained PCs.
- `PCA(n_components=0.95)` selects enough components to retain at least 95% of the variance of the data passed to `fit()`.
- 95% explained variance is **not** 95% classification accuracy. It is a measure of variance in the input features retained by the projection.
- `inverse_transform()` reconstructs an approximation. The discarded components cause information loss.
- Reconstruction MSE measures reconstruction error; it is not a downstream model's predictive error.
- In supervised pipelines, PCA must be fitted within each training fold (e.g. inside a Scikit-Learn `Pipeline`) to avoid data leakage.
- The feature-count ratio `d / n_features` is a simple compression illustration. Actual disk-size savings also depend on numeric dtype, storing the PCA basis/mean, and file-format overhead.

## Book reference

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd Edition, Chapter 8, sections “Choosing the Right Number of Dimensions” and “PCA for Compression.”
