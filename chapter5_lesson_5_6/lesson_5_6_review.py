"""Lesson 5.6 — Chapter 5 Review & Exercises.

Exercises are based on the end-of-chapter exercises in Hands-On Machine
Learning with Scikit-Learn, Keras, and TensorFlow (3rd Edition), Chapter 5.

Offline by default: Exercise 9 (linear classifiers) and Exercise 10 (Wine)
run without downloading data. Exercise 11 downloads California Housing and
is opt-in via --california.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine, make_blobs
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def run_exercise9() -> dict[str, Any]:
    """Compare LinearSVC, linear SVC, and SGDClassifier on one separable dataset."""
    X, y = make_blobs(
        n_samples=320,
        centers=[(-2.0, 0.0), (2.0, 0.0)],
        cluster_std=[0.82, 0.82],
        random_state=RANDOM_STATE,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    linear_svc = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, loss="hinge", dual=True, max_iter=50_000,
                  random_state=RANDOM_STATE),
    )
    kernel_svc = make_pipeline(
        StandardScaler(), SVC(kernel="linear", C=1.0, tol=1e-5)
    )
    sgd_base = make_pipeline(
        StandardScaler(),
        SGDClassifier(loss="hinge", penalty="l2", max_iter=20_000,
                      tol=1e-5, random_state=RANDOM_STATE),
    )
    sgd_search = GridSearchCV(
        sgd_base,
        {"sgdclassifier__alpha": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]},
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )

    models = {
        "LinearSVC (hinge)": linear_svc,
        "SVC (linear kernel)": kernel_svc,
        "SGDClassifier (hinge, tuned alpha)": sgd_search,
    }
    rows = []
    fitted = {}
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        pred = model.predict(X_test)
        predictions[name] = pred
        row = {
            "model": name,
            "train_accuracy": float(accuracy_score(y_train, model.predict(X_train))),
            "test_accuracy": float(accuracy_score(y_test, pred)),
            "test_f1": float(f1_score(y_test, pred)),
            "best_alpha": "",
        }
        if name.startswith("SGDClassifier"):
            row["best_alpha"] = float(model.best_params_["sgdclassifier__alpha"])
        rows.append(row)

    # Compare pairwise test-prediction agreement. Same task/data/split, not a claim
    # that optimization objectives or fitted coefficients are mathematically equal.
    names = list(predictions)
    agreement = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            agreement[f"{names[i]} vs {names[j]}"] = float(
                np.mean(predictions[names[i]] == predictions[names[j]])
            )

    fig, ax = plt.subplots(figsize=(8.5, 5.8))
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.6, X[:, 0].max() + 0.6, 240),
        np.linspace(X[:, 1].min() - 0.6, X[:, 1].max() + 0.6, 240),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    for name, model in fitted.items():
        # Decision functions use each pipeline's own fitted scaler.
        zz = model.decision_function(grid).reshape(xx.shape)
        ax.contour(xx, yy, zz, levels=[0], linewidths=1.7)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=20, label="Class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=20, label="Class 1")
    ax.set(title="Exercise 9 — linear SVM model comparison",
           xlabel="Feature 1", ylabel="Feature 2")
    ax.grid(alpha=0.18)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "01_ex9_linear_classifier_comparison.png", dpi=170)
    plt.close(fig)

    return {
        "dataset": {"n_samples": int(len(y)), "n_features": int(X.shape[1]),
                    "train_samples": int(len(y_train)), "test_samples": int(len(y_test))},
        "metrics": rows,
        "prediction_agreement": agreement,
        "note": "Similar predictions are empirical agreement on this split; the estimators do not have identical optimization procedures.",
    }


def run_exercise10() -> dict[str, Any]:
    """Train an explicit One-vs-All SVM classifier on the Wine dataset."""
    wine = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        wine.data, wine.target, test_size=0.25, random_state=RANDOM_STATE,
        stratify=wine.target,
    )
    model = OneVsRestClassifier(
        make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred).tolist()
    result = {
        "dataset": "sklearn.datasets.load_wine",
        "n_samples": int(len(wine.target)),
        "n_features": int(wine.data.shape[1]),
        "classes": [str(v) for v in wine.target_names.tolist()],
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro")),
        "n_binary_estimators": int(len(model.estimators_)),
        "confusion_matrix": cm,
        "classification_report": classification_report(
            y_test, pred, target_names=wine.target_names, output_dict=True
        ),
    }
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set(title="Exercise 10 — Wine One-vs-All confusion matrix",
           xlabel="Predicted class", ylabel="True class",
           xticks=range(3), yticks=range(3),
           xticklabels=wine.target_names, yticklabels=wine.target_names)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "02_ex10_wine_confusion_matrix.png", dpi=170)
    plt.close(fig)
    return result


def run_exercise11(sample_size: int = 2_000, n_iter: int = 12) -> dict[str, Any]:
    """Optional California Housing SVR search; requires a dataset download/cache."""
    from scipy.stats import loguniform
    from sklearn.datasets import fetch_california_housing
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    housing = fetch_california_housing(as_frame=False)
    X, y = housing.data, housing.target
    rng = np.random.default_rng(RANDOM_STATE)
    take = rng.choice(len(y), size=min(sample_size, len(y)), replace=False)
    X, y = X[take], y[take]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE
    )
    pipeline = make_pipeline(StandardScaler(), SVC())
    # SVR is the regression counterpart of SVC. A list of distributions keeps
    # gamma search specific to the RBF kernel and avoids irrelevant linear combos.
    distributions = [
        {"svr__kernel": ["linear"], "svr__C": loguniform(1e-2, 1e3),
         "svr__epsilon": loguniform(0.01, 1.0)},
        {"svr__kernel": ["rbf"], "svr__C": loguniform(1e-2, 1e3),
         "svr__gamma": loguniform(1e-4, 1e0),
         "svr__epsilon": loguniform(0.01, 1.0)},
    ]
    # Replace SVC with SVR while retaining the same pipeline shape.
    from sklearn.svm import SVR
    pipeline = make_pipeline(StandardScaler(), SVR())
    search = RandomizedSearchCV(
        pipeline, distributions, n_iter=n_iter, cv=3,
        scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE,
        n_jobs=-1, verbose=0,
    )
    search.fit(X_train, y_train)
    pred = search.best_estimator_.predict(X_test)
    result = {
        "dataset": "California Housing",
        "sample_size": int(len(y)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "best_params": search.best_params_,
        "best_cv_rmse": float(-search.best_score_),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "test_mae": float(mean_absolute_error(y_test, pred)),
        "target_unit": "hundreds of thousands of US dollars",
    }
    with (OUT / "exercise11_california_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        for k in ["sample_size", "train_samples", "test_samples", "best_cv_rmse", "test_rmse", "test_mae", "best_params"]:
            writer.writerow({"metric": k, "value": json.dumps(result[k]) if isinstance(result[k], dict) else result[k]})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Chapter 5 SVM review exercises")
    parser.add_argument("--california", action="store_true",
                        help="run Exercise 11 (downloads California Housing if not cached)")
    args = parser.parse_args()

    ex9 = run_exercise9()
    ex10 = run_exercise10()
    payload: dict[str, Any] = {"exercise9": ex9, "exercise10": ex10, "exercise11": None}

    with (OUT / "exercise9_model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ex9["metrics"][0].keys()))
        writer.writeheader(); writer.writerows(ex9["metrics"])
    with (OUT / "exercise10_wine_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["accuracy", "macro_f1", "n_binary_estimators", "n_samples", "n_features", "train_samples", "test_samples"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerow({k: ex10[k] for k in fields})

    if args.california:
        try:
            payload["exercise11"] = run_exercise11()
        except Exception as exc:  # network/cache and platform-specific failures are reported clearly
            payload["exercise11_status"] = f"Skipped/failed: {type(exc).__name__}: {exc}"
            print("Exercise 11 did not complete:", payload["exercise11_status"])

    (HERE / "lesson_5_6_solutions.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Lesson 5.6 — Chapter 5 Review & Exercises")
    print("\nExercise 9 — Linear classifier comparison")
    for row in ex9["metrics"]:
        print(f"{row['model']:<38} train={row['train_accuracy']:.3f} test={row['test_accuracy']:.3f}")
    print("Pairwise test prediction agreement:", ex9["prediction_agreement"])
    print("\nExercise 10 — Wine One-vs-All")
    print(f"Accuracy={ex10['accuracy']:.3f}; macro-F1={ex10['macro_f1']:.3f}; binary estimators={ex10['n_binary_estimators']}")
    if payload["exercise11"]:
        print("\nExercise 11 — California Housing")
        print(payload["exercise11"])
    print("\nSaved outputs to", OUT)


if __name__ == "__main__":
    main()
