# Chapter 3 — Classification (Complete Code Pack)

Companion code for **Chapter 3, “Classification”** of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition* by Aurélien Géron.

This pack follows the chapter's organization:

1. MNIST and a binary 5-detector (`SGDClassifier`)
2. Performance measures: cross-validation, dummy baseline, confusion matrix, precision, recall, F1, thresholds, PR curve, ROC curve, ROC AUC, and Random Forest comparison
3. Multiclass classification: OvR, OvO, SGDClassifier, SVC-style strategies, scaling, and error analysis
4. Multilabel and multioutput classification: KNN multilabel prediction, classifier chains, and noisy-image cleanup
5. The four end-of-chapter exercises: KNN tuning, shift augmentation, Titanic, and spam classification

## Dataset modes

### Offline mode (default)

All scripts and notebooks default to `sklearn.datasets.load_digits`: 1,797 grayscale 8×8 digit images. This is an MNIST-like dataset bundled with scikit-learn, so the examples run without downloading data. This is an **offline preview**, not the book's 70,000-image MNIST dataset.

### Book MNIST mode

The book uses `fetch_openml("mnist_784", as_frame=False)` and the first 60,000 examples for training and the remaining 10,000 for testing. Supported lesson scripts have a `--mnist` flag to fetch this 28×28 dataset. OpenML access is required.

## Setup (Linux)

```bash
unzip chapter3_complete.zip
cd chapter3_complete
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run all offline lesson scripts:

```bash
python run_all_offline.py
```

Open the notebooks:

```bash
jupyter lab
```

## Lesson scripts

```bash
# 3.1 — MNIST / binary 5 detector
python lessons/lesson_3_1_binary/lesson_3_1_binary.py
python lessons/lesson_3_1_binary/lesson_3_1_binary.py --mnist

# 3.2 — performance measures; limit MNIST training rows for a quicker run
python lessons/lesson_3_2_performance/lesson_3_2_performance_measures.py
python lessons/lesson_3_2_performance/lesson_3_2_performance_measures.py --mnist --max-train-samples 10000

# 3.3 — multiclass classification and error analysis
python lessons/lesson_3_3_multiclass/lesson_3_3_multiclass_error_analysis.py
python lessons/lesson_3_3_multiclass/lesson_3_3_multiclass_error_analysis.py --mnist --max-train-samples 4000

# 3.4 — multilabel and multioutput classification
python lessons/lesson_3_4_multilabel_multioutput/lesson_3_4_multilabel_multioutput.py
python lessons/lesson_3_4_multilabel_multioutput/lesson_3_4_multilabel_multioutput.py --mnist --max-train-samples 3000

# 3.5 — exercises; offline digits preview by default
python lessons/lesson_3_5_exercises/lesson_3_5_chapter_exercises.py --quick
```

## End-of-chapter exercises

### Exercise 1 — KNN on full MNIST

```bash
python lessons/lesson_3_5_exercises/lesson_3_5_chapter_exercises.py --mnist-knn
```

Runs a small grid search over `weights` and `n_neighbors`, then reports test accuracy. This can take a long time on the full MNIST dataset because KNN prediction is distance-computation heavy.

### Exercise 2 — Shift-based data augmentation

```bash
python lessons/lesson_3_5_exercises/lesson_3_5_chapter_exercises.py --mnist-augment
```

Creates four one-pixel shifted copies of each training image (left, right, up, down), appends them to the training set, and evaluates the same KNN baseline on the unchanged test set. This can require substantial memory and compute.

### Exercise 3 — Titanic

Put the Titanic `train.csv` in a directory. It must include a `Survived` column.

```bash
python lessons/lesson_3_5_exercises/lesson_3_5_chapter_exercises.py --titanic-dir /path/to/titanic
```

The provided starter pipeline imputes numeric and categorical missing values, scales numeric columns, one-hot encodes categorical columns, and trains Logistic Regression. It is a baseline, not a fully tuned Kaggle solution. The `test.csv` file is not used for validation because it has no `Survived` labels.

### Exercise 4 — Spam classification

Arrange the extracted mail messages into:

```text
/path/to/spam_data/
  ham/
    message_001
    message_002
  spam/
    message_101
    message_102
```

Then run:

```bash
python lessons/lesson_3_5_exercises/lesson_3_5_chapter_exercises.py --spam-dir /path/to/spam_data
```

The baseline uses `TfidfVectorizer` + `MultinomialNB`. The directory should contain enough examples in both classes. For a production evaluation, split by source/thread/time when possible to reduce duplicate-message leakage.

## Outputs

Each lesson writes generated plots, CSV metrics, and JSON results to its own `outputs/` directory. Re-running a script refreshes those outputs.

## Important notes

- Fit preprocessing only on training folds or training data; then transform validation/test data. Do not fit scalers or vectorizers on the test set.
- The offline 8×8 digits data is not a substitute for the book's MNIST results. Accuracy values vary with the dataset, split, model settings, and library versions.
- The Titanic and spam exercises require user-supplied local datasets. No third-party dataset is bundled.
- Code is written as an independent educational companion, following the book's concepts and examples; it is not copied verbatim from the book's source notebooks.
