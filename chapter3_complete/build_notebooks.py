from pathlib import Path
import nbformat as nbf
ROOT = Path(__file__).resolve().parent

def make_nb(path, title, intro, cells):
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}
    }
    nb.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}\n\n**Language:** English–Vietnamese. Default dataset: bundled 8×8 `load_digits` so this notebook runs offline. Set `USE_MNIST = True` to fetch the book's MNIST dataset from OpenML." )]
    for typ, content in cells:
        nb.cells.append(nbf.v4.new_markdown_cell(content) if typ == "md" else nbf.v4.new_code_cell(content))
    nbf.write(nb, path)

bootstrap = '''from pathlib import Path
import sys
ROOT = next((candidate for candidate in [Path.cwd(), *Path.cwd().parents] if (candidate / "src").exists()), Path.cwd())
sys.path.insert(0, str(ROOT / "src"))
from chapter3_utils import load_data, plot_digit, output_dir
import numpy as np
import matplotlib.pyplot as plt
USE_MNIST = False  # change to True to fetch MNIST from OpenML
X_train, X_test, y_train, y_test, image_shape, dataset_name = load_data(USE_MNIST)
print(dataset_name, X_train.shape, X_test.shape)'''

make_nb(ROOT/'lessons/lesson_3_1_binary/lesson_3_1_binary.ipynb',
        'Lesson 3.1 — MNIST & Binary Classification',
        'Build a binary detector for digit 5 using SGDClassifier. Study the data split, labels, fit/predict, and decision scores.', [
    ("code", bootstrap),
    ("md", "## 1. Create binary targets\n`True` means digit 5; `False` means all other digits."),
    ("code", '''y_train_5 = y_train == "5"
y_test_5 = y_test == "5"
print("Positive training examples:", int(y_train_5.sum()))
print("Negative training examples:", int((~y_train_5).sum()))'''),
    ("md", "## 2. Train an SGD classifier\n`SGDClassifier` learns a linear decision function using stochastic gradient updates."),
    ("code", '''from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
clf = SGDClassifier(random_state=42, max_iter=1000, tol=1e-3)
clf.fit(X_train, y_train_5)
y_pred = clf.predict(X_test)
print("Test accuracy:", accuracy_score(y_test_5, y_pred))
print(classification_report(y_test_5, y_pred, target_names=["not 5", "5"]))'''),
    ("md", "## 3. Cross-validation\nAccuracy alone can be misleading for imbalanced classification. We will examine this in Lesson 3.2."),
    ("code", '''from sklearn.model_selection import cross_val_score
scores = cross_val_score(clf, X_train, y_train_5, cv=3, scoring="accuracy", n_jobs=-1)
print("3-fold accuracy:", scores, "mean:", scores.mean())'''),
    ("code", '''idx = int(np.flatnonzero(y_test_5)[0]) if np.any(y_test_5) else 0
fig, ax = plt.subplots(figsize=(3, 3))
plot_digit(X_test[idx], image_shape, ax, f"True=5, prediction={clf.predict(X_test[idx:idx+1])[0]}")
plt.show()''')
])

make_nb(ROOT/'lessons/lesson_3_2_performance/lesson_3_2_performance_measures.ipynb',
        'Lesson 3.2 — Performance Measures',
        'Compare accuracy, dummy baselines, confusion matrices, precision, recall, F1, precision–recall curves, ROC curves, and AUC.', [
    ("code", bootstrap),
    ("code", '''from sklearn.dummy import DummyClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, f1_score,
    precision_recall_curve, roc_curve, roc_auc_score, ConfusionMatrixDisplay)
y_train_5 = y_train == "5"
sgd = make_pipeline(StandardScaler(), SGDClassifier(random_state=42, max_iter=1000, tol=1e-3))
dummy = DummyClassifier(strategy="most_frequent")
print("SGD accuracy:", cross_val_score(sgd, X_train, y_train_5, cv=3, n_jobs=-1))
print("Dummy accuracy:", cross_val_score(dummy, X_train, y_train_5, cv=3, n_jobs=-1))'''),
    ("md", "## 1. Confusion matrix and metrics\nPrecision answers: of predicted positives, how many are correct? Recall answers: of actual positives, how many did we find?"),
    ("code", '''y_pred = cross_val_predict(sgd, X_train, y_train_5, cv=3, n_jobs=-1)
print(confusion_matrix(y_train_5, y_pred))
print("Precision:", precision_score(y_train_5, y_pred))
print("Recall:", recall_score(y_train_5, y_pred))
print("F1:", f1_score(y_train_5, y_pred))
ConfusionMatrixDisplay.from_predictions(y_train_5, y_pred, display_labels=["not 5", "5"])
plt.show()'''),
    ("md", "## 2. Scores, thresholds, PR and ROC curves\nChanging the decision threshold changes the precision–recall trade-off."),
    ("code", '''scores = cross_val_predict(sgd, X_train, y_train_5, cv=3, method="decision_function", n_jobs=-1)
prec, rec, thresholds = precision_recall_curve(y_train_5, scores)
plt.plot(rec, prec); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.grid(); plt.show()
fpr, tpr, _ = roc_curve(y_train_5, scores)
auc = roc_auc_score(y_train_5, scores)
plt.plot(fpr, tpr, label=f"ROC AUC={auc:.3f}"); plt.plot([0,1],[0,1], "k--")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(); plt.grid(); plt.show()'''),
    ("md", "## 3. Random Forest score comparison\nRandomForestClassifier exposes `predict_proba`; an estimated positive-class probability can be used as a score."),
    ("code", '''from sklearn.ensemble import RandomForestClassifier
forest = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
forest.fit(X_train, y_train_5)
proba = forest.predict_proba(X_test)[:, 1]
print("Random Forest test ROC AUC:", roc_auc_score(y_test == "5", proba))''')
])

make_nb(ROOT/'lessons/lesson_3_3_multiclass/lesson_3_3_multiclass_error_analysis.ipynb',
        'Lesson 3.3 — Multiclass Classification & Error Analysis',
        'Learn One-versus-Rest (OvR), One-versus-One (OvO), multiclass scores, feature scaling, and confusion-matrix-based error analysis.', [
    ("code", bootstrap),
    ("code", '''from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, classification_report
model = make_pipeline(StandardScaler(), SGDClassifier(random_state=42, max_iter=1200, tol=1e-3))
cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring="accuracy", n_jobs=-1)
print("CV accuracy:", cv_scores, cv_scores.mean())
y_pred_cv = cross_val_predict(model, X_train, y_train, cv=3, n_jobs=-1)
ConfusionMatrixDisplay.from_predictions(y_train, y_pred_cv, normalize="true", values_format=".0%", cmap="Blues")
plt.show()'''),
    ("md", "## 1. Native multiclass SGD\nScikit-Learn handles multiclass SGDClassifier through a one-versus-the-rest strategy."),
    ("code", '''model.fit(X_train, y_train)
y_test_pred = model.predict(X_test)
print("Test accuracy:", accuracy_score(y_test, y_test_pred))
print(classification_report(y_test, y_test_pred))'''),
    ("md", "## 2. Explicit OvO and OvR\nFor 10 classes, OvO creates 10×9/2 = 45 binary estimators; OvR creates 10."),
    ("code", '''from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.svm import LinearSVC
n = min(1200, len(X_train))
ovo = OneVsOneClassifier(LinearSVC(random_state=42, max_iter=5000)).fit(X_train[:n], y_train[:n])
ovr = OneVsRestClassifier(LinearSVC(random_state=42, max_iter=5000)).fit(X_train[:n], y_train[:n])
print("OvO estimators:", len(ovo.estimators_), "accuracy:", accuracy_score(y_test, ovo.predict(X_test)))
print("OvR estimators:", len(ovr.estimators_), "accuracy:", accuracy_score(y_test, ovr.predict(X_test)))''')
])

make_nb(ROOT/'lessons/lesson_3_4_multilabel_multioutput/lesson_3_4_multilabel_multioutput.ipynb',
        'Lesson 3.4 — Multilabel & Multioutput Classification',
        'Distinguish single-label multiclass, multilabel classification, classifier chains, and multioutput image denoising.', [
    ("code", bootstrap),
    ("code", '''from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
yn = y_train.astype(int); yn_test = y_test.astype(int)
y_multi = np.c_[yn >= 7, yn % 2 == 1]
y_multi_test = np.c_[yn_test >= 7, yn_test % 2 == 1]
knn = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(X_train, y_multi)
y_multi_pred = knn.predict(X_test)
print("Macro F1:", f1_score(y_multi_test, y_multi_pred, average="macro"))
print("Weighted F1:", f1_score(y_multi_test, y_multi_pred, average="weighted"))'''),
    ("md", "## 1. Classifier Chain\nA chain lets later binary estimators use earlier label predictions as additional inputs."),
    ("code", '''from sklearn.multioutput import ClassifierChain
from sklearn.svm import SVC
n = min(1000, len(X_train))
chain = ClassifierChain(SVC(kernel="linear", C=1), cv=3, random_state=42)
chain.fit(X_train[:n], y_multi[:n])
chain_pred = chain.predict(X_test)
print("ClassifierChain macro F1:", f1_score(y_multi_test, chain_pred, average="macro"))'''),
    ("md", "## 2. Multioutput digit denoising\nEach output pixel is a target. This is multioutput-multiclass prediction: many outputs, each with several possible intensity values."),
    ("code", '''rng = np.random.default_rng(42)
X_noisy_train = np.clip(X_train + rng.integers(0, 6, X_train.shape), 0, 16)
X_noisy_test = np.clip(X_test + rng.integers(0, 6, X_test.shape), 0, 16)
n = min(1200, len(X_train))
denoiser = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(X_noisy_train[:n], X_train[:n].astype(int))
clean = denoiser.predict(X_noisy_test[:20])
print("Pixel exact accuracy:", np.mean(clean == X_test[:20].astype(int)))
fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
plot_digit(X_noisy_test[0], image_shape, axes[0], "Noisy")
plot_digit(clean[0], image_shape, axes[1], "Output")
plot_digit(X_test[0], image_shape, axes[2], "Target")
plt.show()''')
])

make_nb(ROOT/'lessons/lesson_3_5_exercises/lesson_3_5_chapter_exercises.ipynb',
        'Lesson 3.5 — Chapter 3 Exercises',
        'Work through the four end-of-chapter exercises: KNN on MNIST, shift data augmentation, Titanic survival classification, and spam detection.', [
    ("md", "## Exercise 1 — KNN hyperparameter search\nThe full MNIST run is optional and may take time. The offline preview uses the bundled 8×8 digits dataset."),
    ("code", '''from pathlib import Path
import sys
ROOT = next((candidate for candidate in [Path.cwd(), *Path.cwd().parents] if (candidate / "src").exists()), Path.cwd())
sys.path.insert(0, str(ROOT / "lessons/lesson_3_5_exercises"))
from lesson_3_5_chapter_exercises import exercise_knn, exercise_augmentation
print(exercise_knn(mnist=False, quick=True))'''),
    ("md", "## Exercise 2 — Data augmentation by one-pixel shifts\nShift only the training images. Never augment or fit on the test set."),
    ("code", '''print(exercise_augmentation(mnist=False, quick=True))'''),
    ("md", "## Exercise 3 — Titanic\nPut a Kaggle/tarball `train.csv` containing `Survived` into a local directory, then pass that directory to `exercise_titanic()`. The pipeline imputes numeric/categorical values, scales numeric features, one-hot encodes categories, and trains Logistic Regression."),
    ("code", '''# Example (uncomment and set your own local directory):
# from pathlib import Path
# from lesson_3_5_chapter_exercises import exercise_titanic
# print(exercise_titanic(Path("/path/to/titanic")))'''),
    ("md", "## Exercise 4 — Spam classifier\nPut email files into `spam/ham/` and `spam/spam/`. The pipeline uses TF-IDF and Multinomial Naive Bayes. Do not mix messages from the same source/thread across train and test when building a production dataset."),
    ("code", '''# Example (uncomment and set your own local directory):
# from lesson_3_5_chapter_exercises import exercise_spam
# print(exercise_spam(Path("/path/to/spam_data")))'''),
    ("md", "## Full MNIST commands\nRun the script from a terminal for full MNIST experiments:\n\n- `python lesson_3_5_chapter_exercises.py --mnist-knn`\n- `python lesson_3_5_chapter_exercises.py --mnist-augment`\n\nThese require OpenML access and can be computationally expensive."),
])
print("Created 5 notebooks")
