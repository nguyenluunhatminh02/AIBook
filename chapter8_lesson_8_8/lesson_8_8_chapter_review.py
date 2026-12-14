#!/usr/bin/env python3
"""Chapter 8 review and exercises for Hands-On Machine Learning, 3rd ed.

Offline preview uses sklearn's small digits dataset. The two book-style MNIST
exercises are optional CLI tasks because fetching MNIST requires internet and
can take substantial compute time.
"""
from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, fetch_openml
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE, MDS, LocallyLinearEmbedding
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

EXERCISE_ANSWERS = [
    {
        "id": 1,
        "question": "What are the main motivations for reducing a dataset's dimensionality? What are the main drawbacks?",
        "answer": "Motivations: speed up training and inference, reduce storage, mitigate some effects of the curse of dimensionality, and enable 2D/3D visualization. Drawbacks: information loss can reduce downstream performance; the pipeline becomes more complex and harder to maintain; an unsuitable projection can discard information relevant to the task."
    },
    {
        "id": 2,
        "question": "What is the curse of dimensionality?",
        "answer": "As dimensionality grows, the volume of the space grows rapidly. With a fixed number of samples, data becomes sparse, points are generally farther apart, local neighborhoods become less informative, and models may need vastly more data or become more prone to overfitting."
    },
    {
        "id": 3,
        "question": "Once a dataset's dimensionality has been reduced, is it possible to reverse the operation?",
        "answer": "Sometimes an approximate inverse is available. PCA provides inverse_transform(); a random projection can be approximately inverted with a pseudo-inverse. The original data is generally not recovered exactly because information was discarded. Some embeddings, such as t-SNE, are primarily visualization mappings and do not provide a general inverse_transform."
    },
    {
        "id": 4,
        "question": "Can PCA be used to reduce the dimensionality of a highly nonlinear dataset?",
        "answer": "PCA can still compute a linear projection, but it does not unroll a curved manifold. It may squash different parts of a nonlinear structure together and lose important relationships. For strongly nonlinear structure, consider manifold-learning methods such as LLE or Isomap, depending on the task."
    },
    {
        "id": 5,
        "question": "For a 1,000-dimensional dataset, if PCA must retain 95% of variance, how many dimensions remain?",
        "answer": "The number cannot be determined from the original dimensionality and 95% threshold alone. It depends on the dataset's variance spectrum. Fit PCA on the training data and find the smallest cumulative explained-variance index reaching 0.95."
    },
    {
        "id": 6,
        "question": "When would you use regular PCA, Incremental PCA, Randomized PCA, or Random Projection?",
        "answer": "Regular PCA: moderate datasets that fit in memory when a variance-maximizing projection is wanted. IncrementalPCA: large or streamed data processed in mini-batches. Randomized PCA: when only a relatively small number of leading components is needed and an approximation is acceptable. Random Projection: when a fast, data-independent projection that approximately preserves pairwise distances is useful."
    },
    {
        "id": 7,
        "question": "How can you evaluate the performance of a dimensionality reduction algorithm?",
        "answer": "Evaluate according to its purpose: downstream validation/test performance for supervised tasks; reconstruction error when inverse transformation exists; pairwise-distance distortion for distance-preserving methods; and neighborhood metrics such as trustworthiness for visualization/manifold embeddings. Also compare runtime and memory."
    },
    {
        "id": 8,
        "question": "Does it make sense to chain two different dimensionality reduction algorithms?",
        "answer": "Yes, when the stages have complementary roles. For example, PCA can first reduce a very high-dimensional input to a moderate number of features, then t-SNE can create a 2D visualization. Validate that the first stage does not discard structure needed by the second. Chaining methods is not automatically beneficial."
    },
]


def save_offline_preview() -> dict:
    """Run an offline demonstration using sklearn's 8x8 digits (not MNIST)."""
    digits = load_digits()
    X = digits.data.astype(np.float64)
    y = digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    rows = []
    for name, A_train, A_test in [
        ("Original features", X_train, X_test),
        ("PCA 95% variance", X_train_pca, X_test_pca),
    ]:
        model = RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
        )
        start = time.perf_counter()
        model.fit(A_train, y_train)
        fit_seconds = time.perf_counter() - start
        pred = model.predict(A_test)
        rows.append({
            "model": name,
            "input_dimensions": A_train.shape[1],
            "fit_seconds": fit_seconds,
            "test_accuracy": accuracy_score(y_test, pred),
        })

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "offline_digits_classifier_preview.csv", index=False)

    # PCA cumulative explained variance curve.
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_train)
    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, linewidth=2)
    ax.axhline(0.95, linestyle="--", label="95% target")
    d95 = int(np.searchsorted(cumulative, 0.95) + 1)
    ax.axvline(d95, linestyle=":", label=f"{d95} components")
    ax.set(title="Offline preview: digits PCA cumulative variance",
           xlabel="Number of components", ylabel="Cumulative explained variance")
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "offline_digits_pca_variance.png", dpi=150)
    plt.close(fig)

    # Small offline t-SNE preview. This is sklearn digits, not the book's first 5,000 MNIST images.
    tsne_params = inspect.signature(TSNE).parameters
    iter_arg = {"max_iter": 750} if "max_iter" in tsne_params else {"n_iter": 750}
    X_tsne_input = PCA(n_components=min(30, X.shape[1]), random_state=RANDOM_STATE).fit_transform(X)
    tsne = TSNE(
        n_components=2, perplexity=30, init="pca", learning_rate="auto",
        random_state=RANDOM_STATE, **iter_arg
    )
    start = time.perf_counter()
    embedding = tsne.fit_transform(X_tsne_input)
    tsne_seconds = time.perf_counter() - start

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(embedding[:, 0], embedding[:, 1], c=y, cmap="tab10", s=8, alpha=0.8)
    ax.set(title="Offline preview: t-SNE on sklearn digits (not MNIST)",
           xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2")
    fig.colorbar(sc, ax=ax, label="Digit class")
    fig.tight_layout()
    fig.savefig(OUT / "offline_digits_tsne.png", dpi=150)
    plt.close(fig)

    summary = {
        "dataset": "sklearn.datasets.load_digits (8x8; offline preview, not MNIST)",
        "samples": int(len(X)),
        "original_features": int(X.shape[1]),
        "pca_95_components": int(pca.n_components_),
        "pca_95_variance": float(pca.explained_variance_ratio_.sum()),
        "tsne_seconds": float(tsne_seconds),
        "classifier_metrics": rows,
    }
    (HERE / "offline_preview_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_book_mnist():
    """Fetch MNIST using the first-60k/train, next-10k/test split in the book exercise."""
    mnist = fetch_openml("mnist_784", as_frame=False, parser="auto")
    X = np.asarray(mnist.data, dtype=np.float32)
    y = np.asarray(mnist.target, dtype=str)
    if len(X) < 70_000:
        raise RuntimeError(f"Expected at least 70,000 MNIST rows, got {len(X)}")
    return X[:60_000], y[:60_000], X[60_000:70_000], y[60_000:70_000]


def run_mnist_classifiers(max_train_samples: int | None = None, rf_estimators: int = 100):
    """Book Exercise 9: compare RF and SGD before/after PCA(95%)."""
    X_train, y_train, X_test, y_test = load_book_mnist()
    if max_train_samples is not None:
        X_train = X_train[:max_train_samples]
        y_train = y_train[:max_train_samples]

    # Fit PCA on training data only to avoid test leakage.
    pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    X_train_pca = pca.fit_transform(X_train)
    pca_fit_seconds = time.perf_counter() - t0
    X_test_pca = pca.transform(X_test)

    rows = []
    for label, A_train, A_test, model in [
        ("RF_original", X_train, X_test,
         RandomForestClassifier(n_estimators=rf_estimators, random_state=RANDOM_STATE, n_jobs=-1)),
        ("RF_PCA95", X_train_pca, X_test_pca,
         RandomForestClassifier(n_estimators=rf_estimators, random_state=RANDOM_STATE, n_jobs=-1)),
        ("SGD_original", X_train, X_test,
         make_pipeline(StandardScaler(), SGDClassifier(random_state=RANDOM_STATE, max_iter=1000, tol=1e-3))),
        ("SGD_PCA95", X_train_pca, X_test_pca,
         make_pipeline(StandardScaler(), SGDClassifier(random_state=RANDOM_STATE, max_iter=1000, tol=1e-3))),
    ]:
        start = time.perf_counter()
        model.fit(A_train, y_train)
        fit_seconds = time.perf_counter() - start
        prediction = model.predict(A_test)
        rows.append({
            "model": label,
            "train_samples": len(X_train),
            "input_dimensions": A_train.shape[1],
            "fit_seconds": fit_seconds,
            "test_accuracy": accuracy_score(y_test, prediction),
        })
        print(f"{label:14s} dims={A_train.shape[1]:3d} fit={fit_seconds:8.2f}s accuracy={rows[-1]['test_accuracy']:.4f}")

    pd.DataFrame(rows).to_csv(OUT / "exercise9_mnist_classifier_metrics.csv", index=False)
    print(f"PCA fit time: {pca_fit_seconds:.2f}s; components={pca.n_components_}; variance={pca.explained_variance_ratio_.sum():.4f}")
    return rows


def run_mnist_tsne(n_samples: int = 5000):
    """Book Exercise 10: t-SNE on the first 5,000 MNIST images."""
    X_train, y_train, _, _ = load_book_mnist()
    X = X_train[:n_samples]
    labels = y_train[:n_samples]
    # Book asks for t-SNE on the first 5,000 images. Keep all 784 pixels as input.
    tsne_params = inspect.signature(TSNE).parameters
    iter_arg = {"max_iter": 1000} if "max_iter" in tsne_params else {"n_iter": 1000}
    tsne = TSNE(
        n_components=2, init="pca", learning_rate="auto",
        random_state=RANDOM_STATE, perplexity=30, **iter_arg
    )
    start = time.perf_counter()
    embedding = tsne.fit_transform(X)
    elapsed = time.perf_counter() - start

    fig, ax = plt.subplots(figsize=(10, 8))
    points = ax.scatter(embedding[:, 0], embedding[:, 1], c=labels.astype(int),
                        cmap="tab10", s=7, alpha=0.75)
    ax.set(title=f"t-SNE of first {n_samples:,} MNIST images",
           xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2")
    fig.colorbar(points, ax=ax, ticks=range(10), label="Digit class")
    fig.tight_layout()
    fig.savefig(OUT / "exercise10_mnist_tsne.png", dpi=160)
    plt.close(fig)

    result = {"samples": int(n_samples), "input_dimensions": int(X.shape[1]),
              "fit_transform_seconds": float(elapsed), "output_dimensions": 2}
    (OUT / "exercise10_mnist_tsne_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"t-SNE completed: {elapsed:.2f}s; saved {OUT / 'exercise10_mnist_tsne.png'}")
    return result



def run_mnist_embedding_comparison(n_samples: int = 800):
    """Optional comparison on a manageable MNIST subset. PCA(50) is a common pre-reduction."""
    X_train, y_train, _, _ = load_book_mnist()
    X = X_train[:n_samples]
    labels = y_train[:n_samples].astype(int)
    # A common PCA pre-reduction keeps the nonlinear methods manageable on 784-D pixels.
    X_50 = PCA(n_components=50, random_state=RANDOM_STATE).fit_transform(X)
    methods = {}

    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    methods["PCA"] = pca2.fit_transform(X_50)

    lle = LocallyLinearEmbedding(n_components=2, n_neighbors=12, random_state=RANDOM_STATE)
    methods["LLE"] = lle.fit_transform(X_50)

    mds_params = inspect.signature(MDS).parameters
    mds_kwargs = {"n_components": 2, "n_init": 1, "max_iter": 120, "random_state": RANDOM_STATE}
    if "normalized_stress" in mds_params:
        mds_kwargs["normalized_stress"] = "auto"
    methods["MDS"] = MDS(**mds_kwargs).fit_transform(X_50)

    tsne_params = inspect.signature(TSNE).parameters
    iter_arg = {"max_iter": 800} if "max_iter" in tsne_params else {"n_iter": 800}
    methods["t-SNE"] = TSNE(n_components=2, perplexity=30, init="pca",
                             learning_rate="auto", random_state=RANDOM_STATE,
                             **iter_arg).fit_transform(X_50)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (name, embedding) in zip(axes.ravel(), methods.items()):
        sc = ax.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap="tab10", s=8, alpha=0.8)
        ax.set_title(name)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
    fig.suptitle(f"MNIST embedding comparison — first {n_samples} samples (PCA pre-reduced to 50D)")
    fig.tight_layout()
    fig.savefig(OUT / "exercise10_mnist_method_comparison.png", dpi=160)
    plt.close(fig)
    print(f"Saved method comparison for {n_samples} MNIST samples")


def main():
    parser = argparse.ArgumentParser(description="Chapter 8 review and exercises")
    parser.add_argument("--offline-demo", action="store_true", help="Run local digits preview; no download")
    parser.add_argument("--mnist-classifiers", action="store_true", help="Run book Exercise 9 (downloads MNIST)")
    parser.add_argument("--mnist-tsne", action="store_true", help="Run book Exercise 10 on first 5,000 MNIST images")
    parser.add_argument("--compare-mnist-methods", action="store_true", help="Compare PCA/LLE/MDS/t-SNE on a smaller MNIST subset")
    parser.add_argument("--compare-samples", type=int, default=800, help="Sample count for method comparison")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Optional smaller train subset for Exercise 9 test runs")
    parser.add_argument("--rf-estimators", type=int, default=100, help="Number of trees in each Random Forest")
    parser.add_argument("--tsne-samples", type=int, default=5000, help="Number of initial MNIST images for t-SNE (book default: 5000)")
    args = parser.parse_args()

    if not any([args.offline_demo, args.mnist_classifiers, args.mnist_tsne, args.compare_mnist_methods]):
        parser.print_help()
        return
    if args.offline_demo:
        print(json.dumps(save_offline_preview(), indent=2))
    if args.mnist_classifiers:
        run_mnist_classifiers(args.max_train_samples, args.rf_estimators)
    if args.mnist_tsne:
        run_mnist_tsne(args.tsne_samples)
    if args.compare_mnist_methods:
        run_mnist_embedding_comparison(args.compare_samples)


if __name__ == "__main__":
    main()
