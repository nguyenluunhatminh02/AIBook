"""Lesson 5.1 — Support Vector Machines: intuition, margin, and support vectors.

Run:
    python lesson_5_1_svm_intuition.py

Dependencies:
    pip install -r requirements.txt
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.svm import SVC


def plot_svm_boundary(model: SVC, X: np.ndarray, y: np.ndarray) -> None:
    """Plot the decision boundary, margins, observations, and support vectors."""
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 400),
        np.linspace(y_min, y_max, 400),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    scores = model.decision_function(grid).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.contourf(xx, yy, scores, levels=[-100, 0, 100], alpha=0.08)
    # The three contours are: negative margin (-1), decision boundary (0), positive margin (+1).
    ax.contour(
        xx,
        yy,
        scores,
        levels=[-1, 0, 1],
        colors="black",
        linestyles=["--", "-", "--"],
        linewidths=[1.5, 2.2, 1.5],
    )

    ax.scatter(X[y == 0, 0], X[y == 0, 1], label="Class 0", s=55)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], label="Class 1", s=55)

    # SVC exposes the observations that define the margin.
    support_vectors = model.support_vectors_
    ax.scatter(
        support_vectors[:, 0],
        support_vectors[:, 1],
        s=180,
        facecolors="none",
        edgecolors="black",
        linewidths=1.8,
        label="Support vectors",
    )

    ax.set(
        title="Linear SVM: widest possible margin between two classes",
        xlabel="Feature 1",
        ylabel="Feature 2",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    plt.show()


def main() -> None:
    # 1) Create a small, two-dimensional teaching dataset.
    #    X contains two features; y contains the class label (0 or 1).
    X, y = make_blobs(
        n_samples=60,
        centers=[(-2.0, 0.0), (2.0, 0.0)],
        cluster_std=0.7,
        random_state=42,
    )

    print("Dataset shape:")
    print(f"X: {X.shape}  (rows = samples, columns = features)")
    print(f"y: {y.shape}  (one class label per sample)")
    print(f"Class counts: {np.bincount(y)}")

    # 2) Train a linear SVM.
    #    C controls the trade-off between margin width and the penalty for margin violations.
    #    We use C=10 here; the next lesson will explore C and feature scaling in more detail.
    svm_clf = SVC(kernel="linear", C=10)
    svm_clf.fit(X, y)

    print("\nModel summary:")
    print(f"Number of support vectors: {len(svm_clf.support_vectors_)}")
    print(f"Support vectors per class: {svm_clf.n_support_}")
    print("Support vector coordinates:")
    print(np.round(svm_clf.support_vectors_, 3))

    # 3) Predict labels for new observations.
    X_new = np.array([
        [-2.0, -0.2],
        [2.0, 0.2],
        [0.0, 0.0],
    ])
    predictions = svm_clf.predict(X_new)
    decision_scores = svm_clf.decision_function(X_new)

    print("\nPredictions:")
    for point, prediction, score in zip(X_new, predictions, decision_scores):
        print(
            f"point={point.tolist()} -> class={prediction}, "
            f"decision_score={score:.3f}"
        )

    print(
        "\nInterpretation: the decision score's sign selects the side of the "
        "decision boundary. Its magnitude relates to distance from the boundary; "
        "it is not a probability."
    )

    # Report the library version used for these results (reproducibility).
    import sklearn
    print(f"\nScikit-Learn version: {sklearn.__version__}")

    # 4) Visualize the decision boundary, margin, and support vectors.
    plot_svm_boundary(svm_clf, X, y)


if __name__ == "__main__":
    main()
