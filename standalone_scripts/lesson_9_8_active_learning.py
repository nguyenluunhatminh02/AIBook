"""Chapter 9, Lesson 8: Active Learning with Uncertainty Sampling.

This lab simulates a human annotator (oracle) using the hidden training labels.
The model never receives labels for the unlabeled pool until a sample is queried.
The test set is kept separate and is used only for evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


@dataclass
class RoundResult:
    round_number: int
    labeled_count: int
    accuracy: float
    queried_indices: np.ndarray


def build_classifier(random_state: int) -> LogisticRegression:
    return LogisticRegression(
        max_iter=5_000,
        solver="lbfgs",
        random_state=random_state,
    )


def choose_queries(
    model: LogisticRegression,
    X_pool: np.ndarray,
    pool_indices: np.ndarray,
    batch_size: int,
    strategy: Literal["uncertainty", "random"],
    rng: np.random.Generator,
) -> np.ndarray:
    """Return global training-set indices to request labels for."""
    if len(pool_indices) == 0:
        return np.empty(0, dtype=int)

    size = min(batch_size, len(pool_indices))
    if strategy == "random":
        return rng.choice(pool_indices, size=size, replace=False)

    if strategy == "uncertainty":
        # Low confidence = small maximum predicted class probability.
        probabilities = model.predict_proba(X_pool)
        confidence = probabilities.max(axis=1)
        selected_positions = np.argpartition(confidence, size - 1)[:size]
        return pool_indices[selected_positions]

    raise ValueError(f"Unknown strategy: {strategy}")


def run_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    initial_indices: np.ndarray,
    batch_size: int,
    rounds: int,
    strategy: Literal["uncertainty", "random"],
    random_state: int,
) -> list[RoundResult]:
    rng = np.random.default_rng(random_state)
    labeled_indices = initial_indices.copy()
    unlabeled_mask = np.ones(len(X_train), dtype=bool)
    unlabeled_mask[labeled_indices] = False
    results: list[RoundResult] = []

    for round_number in range(rounds + 1):
        model = build_classifier(random_state)
        model.fit(X_train[labeled_indices], y_train[labeled_indices])
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        results.append(
            RoundResult(
                round_number=round_number,
                labeled_count=len(labeled_indices),
                accuracy=float(accuracy),
                queried_indices=np.empty(0, dtype=int),
            )
        )

        if round_number == rounds or not unlabeled_mask.any():
            break

        pool_indices = np.flatnonzero(unlabeled_mask)
        X_pool = X_train[pool_indices]
        queried = choose_queries(
            model=model,
            X_pool=X_pool,
            pool_indices=pool_indices,
            batch_size=batch_size,
            strategy=strategy,
            rng=rng,
        )

        # SIMULATED HUMAN ANNOTATION:
        # Access labels only for queried samples, then add them to the labeled set.
        # In a real project, a human expert supplies these labels.
        unlabeled_mask[queried] = False
        labeled_indices = np.concatenate([labeled_indices, queried])
        results[-1].queried_indices = queried

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=str(OUTPUT_DIR / "lesson_9_8_active_learning.png"))
    args = parser.parse_args()

    if args.initial <= 0 or args.batch_size <= 0 or args.rounds < 0:
        raise SystemExit("initial and batch-size must be positive; rounds cannot be negative")

    digits = load_digits()
    X = digits.data.astype(np.float64)
    y = digits.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=args.seed,
        stratify=y,
    )

    if args.initial >= len(X_train):
        raise SystemExit("initial labeled count must be smaller than training set size")

    rng = np.random.default_rng(args.seed)
    initial_indices = rng.choice(
        len(X_train), size=args.initial, replace=False
    )

    uncertainty_results = run_experiment(
        X_train, y_train, X_test, y_test,
        initial_indices, args.batch_size, args.rounds,
        "uncertainty", args.seed + 1,
    )
    random_results = run_experiment(
        X_train, y_train, X_test, y_test,
        initial_indices, args.batch_size, args.rounds,
        "random", args.seed + 2,
    )

    print("=== Dataset ===")
    print(f"X shape: {X.shape}")
    print(f"Train shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")
    print("Initial labeled indices are shared by both strategies.")
    print("The test set is never used for querying or training.")
    print("Unlabeled pool labels are accessed only when a sample is queried (simulated oracle).")

    print("\n=== Active learning: uncertainty sampling ===")
    for item in uncertainty_results:
        stage = "initial labeled set" if item.round_number == 0 else "after acquisition"
        print(
            f"Round {item.round_number:02d} | labeled={item.labeled_count:4d} "
            f"| test_accuracy={item.accuracy:.4f} | {stage}"
        )

    print("\n=== Baseline: random sampling ===")
    for item in random_results:
        stage = "initial labeled set" if item.round_number == 0 else "after acquisition"
        print(
            f"Round {item.round_number:02d} | labeled={item.labeled_count:4d} "
            f"| test_accuracy={item.accuracy:.4f} | {stage}"
        )

    print("\n=== Final comparison ===")
    print(f"Uncertainty sampling: {uncertainty_results[-1].accuracy:.4f}")
    print(f"Random sampling:      {random_results[-1].accuracy:.4f}")
    print(
        "Note: one seeded run is illustrative; active learning is not guaranteed "
        "to beat random sampling on every dataset or run."
    )

    rounds_x = [item.labeled_count for item in uncertainty_results]
    random_x = [item.labeled_count for item in random_results]
    uncertainty_y = [item.accuracy for item in uncertainty_results]
    random_y = [item.accuracy for item in random_results]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(rounds_x, uncertainty_y, marker="o", label="Uncertainty sampling")
    ax.plot(random_x, random_y, marker="s", label="Random sampling")
    ax.set_title("Active Learning on the Digits Dataset")
    ax.set_xlabel("Number of labeled training samples")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    print(f"\nSaved plot: {args.output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
