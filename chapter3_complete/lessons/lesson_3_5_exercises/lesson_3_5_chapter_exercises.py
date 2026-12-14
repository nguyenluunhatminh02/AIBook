from __future__ import annotations
import argparse, sys, re, email
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import shift
from sklearn.datasets import fetch_openml, load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from chapter3_utils import output_dir, save_json


def load_digits_data(mnist=False):
    if mnist:
        ds = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
        X = np.asarray(ds.data, dtype=np.float32); y = np.asarray(ds.target).astype(str)
        return X[:60000], X[60000:], y[:60000], y[60000:], (28, 28)
    ds = load_digits()
    X = ds.data.astype(np.float32); y = ds.target.astype(str)
    return (*train_test_split(X, y, test_size=.25, random_state=42, stratify=y), (8, 8))


def exercise_knn(mnist=False, quick=False):
    X_train, X_test, y_train, y_test, _ = load_digits_data(mnist)
    if quick:
        X_train, y_train = X_train[:min(5000, len(X_train))], y_train[:min(5000, len(y_train))]
    grid = GridSearchCV(KNeighborsClassifier(),
        {"n_neighbors": [3, 4, 5], "weights": ["uniform", "distance"]},
        cv=3, scoring="accuracy", n_jobs=1)
    grid.fit(X_train, y_train)
    pred = grid.predict(X_test)
    return {"best_params": grid.best_params_, "best_cv_accuracy": grid.best_score_,
            "test_accuracy": accuracy_score(y_test, pred), "train_samples": len(X_train), "test_samples": len(X_test)}


def exercise_augmentation(mnist=False, quick=False):
    X_train, X_test, y_train, y_test, shape = load_digits_data(mnist)
    if quick:
        X_train, y_train = X_train[:min(4000, len(X_train))], y_train[:min(4000, len(y_train))]
    base = KNeighborsClassifier(n_neighbors=4, weights="distance")
    base.fit(X_train, y_train)
    base_acc = accuracy_score(y_test, base.predict(X_test))
    images = X_train.reshape(-1, *shape)
    augmented = [X_train]
    labels = [y_train]
    for delta in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        moved = np.asarray([shift(img, delta, cval=0, order=0, mode="constant") for img in images])
        augmented.append(moved.reshape(len(moved), -1)); labels.append(y_train)
    X_aug = np.vstack(augmented); y_aug = np.concatenate(labels)
    model = KNeighborsClassifier(n_neighbors=4, weights="distance")
    model.fit(X_aug, y_aug)
    aug_acc = accuracy_score(y_test, model.predict(X_test))
    return {"baseline_test_accuracy": base_acc, "augmented_test_accuracy": aug_acc,
            "augmented_train_samples": len(X_aug), "original_train_samples": len(X_train)}


def exercise_titanic(data_dir: Path):
    train_path = data_dir / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Expected {train_path}. Put Kaggle/tarball train.csv in --titanic-dir")
    df = pd.read_csv(train_path)
    if "Survived" not in df: raise ValueError("train.csv must contain the 'Survived' target column")
    y = df["Survived"].astype(int)
    X = df.drop(columns=["Survived"])
    # Remove high-cardinality/free-text identifiers that are not useful in this baseline.
    X = X.drop(columns=[c for c in ["Name", "Ticket", "Cabin"] if c in X], errors="ignore")
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric))
    if categorical:
        transformers.append(("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical))
    pre = ColumnTransformer(transformers)
    model = Pipeline([("preprocess", pre), ("classifier", LogisticRegression(max_iter=2000, random_state=42))])
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
    model.fit(X_tr, y_tr); pred = model.predict(X_val)
    return {"validation_accuracy": accuracy_score(y_val, pred), "validation_report": classification_report(y_val, pred, output_dict=True),
            "features": list(X.columns), "rows": len(df)}


def exercise_spam(data_dir: Path):
    # Expected structure: spam_dir/ham/*.eml|*.txt and spam_dir/spam/*.eml|*.txt
    texts, labels = [], []
    for label in ("ham", "spam"):
        folder = data_dir / label
        if not folder.exists(): continue
        for path in folder.rglob("*"):
            if path.is_file():
                raw = path.read_text(encoding="latin-1", errors="ignore")
                msg = email.message_from_string(raw)
                body = msg.get_payload(decode=False)
                if isinstance(body, list):
                    body = " ".join(str(part.get_payload()) for part in body)
                texts.append(str(body if body is not None else raw)); labels.append(label)
    if len(set(labels)) < 2 or min(labels.count("ham"), labels.count("spam")) < 2:
        raise ValueError("Need at least 2 files in each folder: spam_dir/ham and spam_dir/spam")
    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=.25, random_state=42, stratify=labels)
    model = Pipeline([("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", stop_words="english", max_features=50000)),
                      ("classifier", MultinomialNB())])
    model.fit(X_tr, y_tr); pred = model.predict(X_te)
    return {"test_accuracy": accuracy_score(y_te, pred), "test_report": classification_report(y_te, pred, output_dict=True),
            "train_emails": len(X_tr), "test_emails": len(X_te)}


def main():
    parser = argparse.ArgumentParser(description="Chapter 3 exercises: MNIST KNN/data augmentation, Titanic, spam")
    parser.add_argument("--mnist-knn", action="store_true", help="Exercise 1: tune KNN on full MNIST; network required, can be slow")
    parser.add_argument("--mnist-augment", action="store_true", help="Exercise 2: shift-augment full MNIST; network required, can be expensive")
    parser.add_argument("--quick", action="store_true", help="Use smaller subsets for code smoke tests")
    parser.add_argument("--titanic-dir", type=Path, help="Directory containing train.csv")
    parser.add_argument("--spam-dir", type=Path, help="Directory containing ham/ and spam/ folders")
    args = parser.parse_args()
    results = {}
    out = output_dir(__file__)
    if args.mnist_knn:
        print("Running Exercise 1 (MNIST KNN grid search)...")
        results["exercise_1_mnist_knn"] = exercise_knn(mnist=True, quick=args.quick)
    if args.mnist_augment:
        print("Running Exercise 2 (MNIST shift augmentation)...")
        results["exercise_2_mnist_augmentation"] = exercise_augmentation(mnist=True, quick=args.quick)
    if args.titanic_dir:
        print("Running Exercise 3 (Titanic)...")
        results["exercise_3_titanic"] = exercise_titanic(args.titanic_dir)
    if args.spam_dir:
        print("Running Exercise 4 (SpamAssassin-style folders)...")
        results["exercise_4_spam"] = exercise_spam(args.spam_dir)
    if not any([args.mnist_knn, args.mnist_augment, args.titanic_dir, args.spam_dir]):
        print("No external-data exercise selected. Running offline digits preview for Exercises 1–2.")
        results["exercise_1_digits_preview"] = exercise_knn(mnist=False, quick=True)
        results["exercise_2_digits_preview"] = exercise_augmentation(mnist=False, quick=True)
    save_json(results, out / "chapter3_exercise_results.json")
    print(results)

if __name__ == "__main__": main()
