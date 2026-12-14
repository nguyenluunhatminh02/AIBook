#!/usr/bin/env python3
"""Generate solution data for Lesson 9.8: Active Learning with Uncertainty Sampling.

Outputs:
- lesson_9_8_solutions.json: All data for interactive HTML lesson
- outputs/active_learning_curve.png: Accuracy vs labeled-count curves
- outputs/active_learning_rounds.csv: Per-round table for both strategies
"""
from __future__ import annotations

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs"
OUT_DIR.mkdir(exist_ok=True)

INITIAL = 50
BATCH_SIZE = 25
ROUNDS = 6
SEED = 42


def build_classifier(random_state: int) -> LogisticRegression:
    return LogisticRegression(max_iter=5_000, solver="lbfgs", random_state=random_state)


def choose_queries(model, X_pool, pool_indices, batch_size, strategy, rng):
    """Return global training-set indices to request labels for."""
    if len(pool_indices) == 0:
        return np.empty(0, dtype=int)
    size = min(batch_size, len(pool_indices))
    if strategy == "random":
        return rng.choice(pool_indices, size=size, replace=False)
    if strategy == "uncertainty":
        probabilities = model.predict_proba(X_pool)
        confidence = probabilities.max(axis=1)
        selected_positions = np.argpartition(confidence, size - 1)[:size]
        return pool_indices[selected_positions]
    raise ValueError(f"Unknown strategy: {strategy}")


def run_experiment(X_train, y_train, X_test, y_test, initial_indices,
                   batch_size, rounds, strategy, random_state):
    rng = np.random.default_rng(random_state)
    labeled_indices = initial_indices.copy()
    unlabeled_mask = np.ones(len(X_train), dtype=bool)
    unlabeled_mask[labeled_indices] = False
    results = []

    for round_number in range(rounds + 1):
        model = build_classifier(random_state)
        model.fit(X_train[labeled_indices], y_train[labeled_indices])
        predictions = model.predict(X_test)
        accuracy = float(accuracy_score(y_test, predictions))

        # Mean confidence of the batch that was just queried (None for round 0).
        queried = np.empty(0, dtype=int)
        mean_conf = None
        results.append({
            "round": round_number,
            "labeled_count": int(len(labeled_indices)),
            "accuracy": round(accuracy, 4),
            "mean_query_confidence": mean_conf,
            "queried_indices": [],
        })

        if round_number == rounds or not unlabeled_mask.any():
            break

        pool_indices = np.flatnonzero(unlabeled_mask)
        queried = choose_queries(
            model=model,
            X_pool=X_train[pool_indices],
            pool_indices=pool_indices,
            batch_size=batch_size,
            strategy=strategy,
            rng=rng,
        )
        # Confidence of the queried batch under the current model.
        conf = model.predict_proba(X_train[queried]).max(axis=1)
        results[-1]["mean_query_confidence"] = round(float(conf.mean()), 4)
        results[-1]["queried_indices"] = [int(i) for i in queried]

        unlabeled_mask[queried] = False
        labeled_indices = np.concatenate([labeled_indices, queried])

    return results


def main() -> None:
    digits = load_digits()
    X = digits.data.astype(np.float64)
    y = digits.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y,
    )

    rng = np.random.default_rng(SEED)
    initial_indices = rng.choice(len(X_train), size=INITIAL, replace=False)

    uncertainty_results = run_experiment(
        X_train, y_train, X_test, y_test,
        initial_indices, BATCH_SIZE, ROUNDS, "uncertainty", SEED + 1,
    )
    random_results = run_experiment(
        X_train, y_train, X_test, y_test,
        initial_indices, BATCH_SIZE, ROUNDS, "random", SEED + 2,
    )

    # ── Terminal-style transcript (verbatim script output) ──
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("=== Dataset ===")
        print(f"X shape: {X.shape}")
        print(f"Train shape: {X_train.shape}")
        print(f"Test shape: {X_test.shape}")
        print("Initial labeled indices are shared by both strategies.")
        print("The test set is never used for querying or training.")
        print("Unlabeled pool labels are accessed only when a sample is queried (simulated oracle).")
        print("\n=== Active learning: uncertainty sampling ===")
        for item in uncertainty_results:
            stage = "initial labeled set" if item["round"] == 0 else "after acquisition"
            print(f"Round {item['round']:02d} | labeled={item['labeled_count']:4d} "
                  f"| test_accuracy={item['accuracy']:.4f} | {stage}")
        print("\n=== Baseline: random sampling ===")
        for item in random_results:
            stage = "initial labeled set" if item["round"] == 0 else "after acquisition"
            print(f"Round {item['round']:02d} | labeled={item['labeled_count']:4d} "
                  f"| test_accuracy={item['accuracy']:.4f} | {stage}")
        print("\n=== Final comparison ===")
        print(f"Uncertainty sampling: {uncertainty_results[-1]['accuracy']:.4f}")
        print(f"Random sampling:      {random_results[-1]['accuracy']:.4f}")
        print("Note: one seeded run is illustrative; active learning is not guaranteed "
              "to beat random sampling on every dataset or run.")
    terminal_output = buf.getvalue()

    # ── Comparison rows for the interactive table ──
    comparison = []
    for u, r in zip(uncertainty_results, random_results):
        comparison.append({
            "round": u["round"],
            "labeled_count": u["labeled_count"],
            "uncertainty_acc": u["accuracy"],
            "random_acc": r["accuracy"],
            "delta": round(u["accuracy"] - r["accuracy"], 4),
        })

    # ── Plot: accuracy vs labeled count ──
    xs_u = [r["labeled_count"] for r in uncertainty_results]
    ys_u = [r["accuracy"] for r in uncertainty_results]
    xs_r = [r["labeled_count"] for r in random_results]
    ys_r = [r["accuracy"] for r in random_results]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(xs_u, ys_u, marker="o", label="Uncertainty sampling")
    ax.plot(xs_r, ys_r, marker="s", label="Random sampling")
    ax.set_title("Active Learning on the Digits Dataset")
    ax.set_xlabel("Number of labeled training samples")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "active_learning_curve.png", dpi=160)
    plt.close(fig)

    # ── CSV ──
    with open(OUT_DIR / "active_learning_rounds.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "round", "labeled_count",
            "uncertainty_acc", "random_acc", "delta",
            "uncertainty_mean_query_confidence", "random_mean_query_confidence",
        ])
        for u, r, c in zip(uncertainty_results, random_results, comparison):
            writer.writerow([
                u["round"], u["labeled_count"],
                f"{u['accuracy']:.4f}", f"{r['accuracy']:.4f}", f"{c['delta']:+.4f}",
                "" if u["mean_query_confidence"] is None else f"{u['mean_query_confidence']:.4f}",
                "" if r["mean_query_confidence"] is None else f"{r['mean_query_confidence']:.4f}",
            ])

    # ── Sanity assertions ──
    assert len(uncertainty_results) == ROUNDS + 1
    assert len(random_results) == ROUNDS + 1
    assert uncertainty_results[0]["labeled_count"] == INITIAL
    assert random_results[0]["labeled_count"] == INITIAL
    assert uncertainty_results[-1]["labeled_count"] == INITIAL + BATCH_SIZE * ROUNDS
    assert uncertainty_results[0]["accuracy"] == random_results[0]["accuracy"]
    for row in comparison:
        assert abs(row["delta"] - (row["uncertainty_acc"] - row["random_acc"])) < 1e-9

    # ── JSON ──
    solutions = {
        "meta": {
            "dataset": "sklearn digits",
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_classes": int(len(np.unique(y))),
            "train_size": int(X_train.shape[0]),
            "test_size": int(X_test.shape[0]),
            "initial_labeled": INITIAL,
            "batch_size": BATCH_SIZE,
            "rounds": ROUNDS,
            "seed": SEED,
            "split": "75/25 stratify, random_state=42",
            "classifier": "LogisticRegression(max_iter=5000, solver=lbfgs)",
            "uncertainty_seed": SEED + 1,
            "random_seed": SEED + 2,
        },
        "uncertainty": uncertainty_results,
        "random": random_results,
        "comparison": comparison,
        "final": {
            "uncertainty": uncertainty_results[-1]["accuracy"],
            "random": random_results[-1]["accuracy"],
            "delta": round(uncertainty_results[-1]["accuracy"] - random_results[-1]["accuracy"], 4),
        },
        "terminal_output": terminal_output,
    }

    with open(HERE / "lesson_9_8_solutions.json", "w") as f:
        json.dump(solutions, f, indent=2)

    print("Generated lesson_9_8_solutions.json")
    print("Generated outputs/active_learning_curve.png")
    print("Generated outputs/active_learning_rounds.csv")
    print()
    print(terminal_output)
    print("Sanity assertions: OK")


if __name__ == "__main__":
    main()
