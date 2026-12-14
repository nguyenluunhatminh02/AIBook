# Chapter 3 — Exercise Guide & Solutions

The explanations follow the 4 end-of-chapter exercises in the uploaded 3rd-edition PDF. Code is provided in `lessons/lesson_3_5_exercises/lesson_3_5_chapter_exercises.py`.

## Exercise 1 — MNIST classifier above 97% test accuracy

Use `KNeighborsClassifier` and tune at least `weights` and `n_neighbors` with cross-validation. The book specifically suggests a grid search on those hyperparameters.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

param_grid = {
    "n_neighbors": [3, 4, 5],
    "weights": ["uniform", "distance"],
}
search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=3, scoring="accuracy", n_jobs=-1)
search.fit(X_train, y_train)
y_pred = search.predict(X_test)
```

The full MNIST command is `--mnist-knn`. Do not assume a particular score before running the full data: the result depends on the exact split, grid, and library configuration.

## Exercise 2 — Shift augmentation

Generate one-pixel translations in four directions for **training images only**, append the shifted images and duplicate the matching labels, then train/evaluate the selected model. Keep the original test set unchanged.

```python
from scipy.ndimage import shift

augmented_X = [X_train]
augmented_y = [y_train]
for delta in ((0, 1), (0, -1), (1, 0), (-1, 0)):
    shifted = np.asarray([
        shift(img.reshape(28, 28), delta, cval=0, order=0, mode="constant").ravel()
        for img in X_train
    ])
    augmented_X.append(shifted)
    augmented_y.append(y_train)

X_train_aug = np.vstack(augmented_X)
y_train_aug = np.concatenate(augmented_y)
```

The script includes this operation and reports baseline versus augmented test accuracy. For 60,000 MNIST images, this expands training data to 300,000 samples, so memory and prediction time increase considerably.

## Exercise 3 — Titanic survival classification

Treat `Survived` as the target, split the labeled training CSV into train/validation sets, and preprocess numeric and categorical features separately. A solid baseline is:

- Numeric: median imputation + scaling.
- Categorical: most-frequent imputation + one-hot encoding.
- Classifier: Logistic Regression.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.linear_model import LogisticRegression

numeric_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
category_pipe = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)
preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_columns),
    ("cat", category_pipe, categorical_columns),
])
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
])
```

The provided script expects `train.csv` locally and uses an internal stratified validation split. It does not treat Kaggle `test.csv` as labeled data.

## Exercise 4 — Spam classifier

Convert each email into a sparse text representation and try more than one classifier. The provided baseline uses TF-IDF plus Multinomial Naive Bayes; the same vectorizer can be paired with `SGDClassifier` for comparison.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

spam_model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", stop_words="english")),
    ("classifier", MultinomialNB()),
])
spam_model.fit(text_train, label_train)
```

Useful preprocessing hyperparameters include lowercasing, punctuation handling, URL/number normalization, and header removal. Evaluate both precision and recall: a spam filter with high accuracy but poor recall may let too much spam through; one with poor precision may incorrectly hide legitimate email.

The script expects local folders `ham/` and `spam/`; it does not download or redistribute the Apache SpamAssassin corpus.
