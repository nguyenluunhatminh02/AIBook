"""Read multiple CSV shards with tf.data and train a small regression model.

Creates synthetic housing-like data so the lab is reproducible and does not
need a separate download. The pipeline uses list_files(), interleave(),
TextLineDataset, decode_csv(), map(), shuffle(), batch(), and prefetch().

Run: python 01_csv_input_pipeline.py --epochs 5
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

FEATURE_COUNT = 8
CSV_DEFAULTS = [tf.constant(0.0, tf.float32)] * (FEATURE_COUNT + 1)


def make_csv_splits(output_dir: Path, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_samples = 12_000
    X = rng.normal(size=(n_samples, FEATURE_COUNT)).astype(np.float32)
    weights = np.array([1.8, -0.9, 0.5, 0.2, -0.4, 1.1, 0.7, -0.3], dtype=np.float32)
    noise = rng.normal(scale=0.25, size=n_samples).astype(np.float32)
    y = (X @ weights + noise).astype(np.float32)

    order = rng.permutation(n_samples)
    X, y = X[order], y[order]
    n_train, n_valid = 9_000, 1_500
    splits = {
        "train": (X[:n_train], y[:n_train]),
        "valid": (X[n_train:n_train + n_valid], y[n_train:n_train + n_valid]),
        "test": (X[n_train + n_valid:], y[n_train + n_valid:]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, (features, targets) in splits.items():
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        # Write four shards per split to demonstrate parallel file reading.
        for shard_id, indices in enumerate(np.array_split(np.arange(len(features)), 4)):
            path = split_dir / f"part-{shard_id:02d}.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([f"feature_{i}" for i in range(FEATURE_COUNT)] + ["target"])
                for i in indices:
                    writer.writerow([f"{v:.7f}" for v in features[i]] + [f"{targets[i]:.7f}"])

    mean = X[:n_train].mean(axis=0)
    std = X[:n_train].std(axis=0)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32), y[n_train + n_valid:]


def parse_csv_line(line: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    fields = tf.io.decode_csv(line, record_defaults=CSV_DEFAULTS)
    return tf.stack(fields[:-1]), tf.stack(fields[-1:])


def make_dataset(pattern: str, mean: np.ndarray, std: np.ndarray,
                 training: bool, batch_size: int = 32) -> tf.data.Dataset:
    files = tf.data.Dataset.list_files(pattern, shuffle=training, seed=42)
    dataset = files.interleave(
        lambda filename: tf.data.TextLineDataset(filename).skip(1),
        cycle_length=4,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=not training,
    )
    dataset = dataset.map(parse_csv_line, num_parallel_calls=tf.data.AUTOTUNE)
    mean_tensor = tf.constant(mean)
    std_tensor = tf.constant(std)
    dataset = dataset.map(
        lambda x, y: ((x - mean_tensor) / std_tensor, y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if training:
        dataset = dataset.shuffle(2_000, seed=42, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--data-dir", type=Path, default=Path("data/csv_demo"))
    args = parser.parse_args()

    mean, std, _ = make_csv_splits(args.data_dir)
    train_ds = make_dataset(str(args.data_dir / "train" / "*.csv"), mean, std, True, args.batch_size)
    valid_ds = make_dataset(str(args.data_dir / "valid" / "*.csv"), mean, std, False, args.batch_size)
    test_ds = make_dataset(str(args.data_dir / "test" / "*.csv"), mean, std, False, args.batch_size)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FEATURE_COUNT,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    model.fit(train_ds, validation_data=valid_ds, epochs=args.epochs)
    print("Test metrics:", model.evaluate(test_ds, return_dict=True))

    model_path = Path("models/csv_pipeline_regressor.keras")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    print("Saved:", model_path)


if __name__ == "__main__":
    main()
