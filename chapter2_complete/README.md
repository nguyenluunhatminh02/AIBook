# Chapter 2 — End-to-End Machine Learning Project

A complete, runnable practice package aligned with **Chapter 2** of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition)* by Aurélien Géron.

## What's included

- Six lesson folders (2.1–2.6), each with a Python script and Jupyter notebook.
- `chapter2_project.py`: shared dataset loader, stratified split, custom transformers, preprocessing pipeline, model evaluation, tuning, confidence interval, persistence, and input-profile diagnostics.
- `exercises/chapter2_exercises.py`: implementations for all six end-of-chapter exercises.
- A deterministic synthetic offline dataset with the same feature schema, so the notebooks can run without network access.
- Optional loader for the original book dataset `housing.tgz`.
- Charts, CSVs, JSON summaries, a saved model, and result reports under `outputs/`.

> **Dataset transparency:** The default mode uses a synthetic offline teaching sample with the same columns and a similar missing-value/categorical structure. It is **not** the original California census data and its scores are not the book's scores. Use `--real` to download the original modified California Housing dataset from the URL specified in the book: `https://github.com/ageron/data/raw/main/housing.tgz`.

## Chapter map

| Lesson | Contents |
|---|---|
| 2.1 | Business objective, supervised regression framing, load data, stratified train/test split by income category |
| 2.2 | EDA, histograms, geographic visualization, correlations, attribute combinations |
| 2.3 | Missing-value imputation, one-hot encoding, feature engineering, log transforms, scaling, ColumnTransformer, custom geographic cluster similarities |
| 2.4 | Linear Regression, Decision Tree, Random Forest, cross-validation RMSE |
| 2.5 | GridSearchCV, RandomizedSearchCV, feature importance, avoid test-set tuning |
| 2.6 | Final test evaluation, confidence interval, save/reload with joblib, input-profile monitoring |

## Linux setup

```bash
unzip chapter2_complete.zip
cd chapter2_complete
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the full offline project:

```bash
python run_all_offline.py
```

Run a single lesson:

```bash
python run_chapter2.py --lesson 2.1
python run_chapter2.py --lesson 2.2
python run_chapter2.py --lesson 2.3
python run_chapter2.py --lesson 2.4
python run_chapter2.py --lesson 2.5
python run_chapter2.py --lesson 2.6
```

Use the original dataset (requires internet):

```bash
python run_chapter2.py --real
python run_chapter2.py --real --lesson 2.3
```

Open notebooks:

```bash
jupyter lab
```

Open a notebook in `lessons/lesson_2_x_.../`. Start Jupyter from the project root so `chapter2_project.py` is importable.

## Exercises

```bash
# Exercises 2–6 on the offline sample; Exercise 1 SVR is skipped by default because it is slower.
python exercises/chapter2_exercises.py

# Run the SVR hyperparameter search too (3-fold CV, at most 5,000 train rows).
python exercises/chapter2_exercises.py --include-svr --exercise 1

# Run a single exercise (1–6)
python exercises/chapter2_exercises.py --exercise 6

# Use original book housing data
python exercises/chapter2_exercises.py --real --exercise 2
```

Exercise 4 fits a KNN regressor using latitude/longitude and the training targets, then appends a local-price estimate as an extra feature. Its training-row feature values use leave-one-out neighbor estimates to avoid each row trivially using its own target. Exercise 6 reimplements a StandardScaler-style transformer with `inverse_transform()` and feature-name support.

## Important ML practice

1. Keep the test set aside until final evaluation.
2. Fit imputation, encoding, scaling, clustering, and feature selection only on the training data through pipelines.
3. Tune hyperparameters using training-set cross-validation.
4. Do not choose models or settings by repeatedly checking test results.
5. The included input-profile comparison is a basic monitoring illustration, not a complete MLOps drift solution.

## Reproducibility

Random seeds are set to 42 in the default examples. Exact scores may differ across library versions, CPU architectures, and the choice of real versus synthetic data. Model persistence uses joblib; only load model files you trust.
