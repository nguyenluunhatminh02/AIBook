"""Shared helpers for Chapter 15 sequence-processing labs.

The book's worked example uses Chicago Transit Authority daily bus/rail
ridership. Put the CSV at datasets/CTA_-_Ridership_-_Daily_Boarding_Totals.csv.
When it is absent, these labs use a clearly-labelled synthetic weekly series.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CTA_CSV = ROOT / "datasets" / "CTA_-_Ridership_-_Daily_Boarding_Totals.csv"


def make_synthetic_ridership(start="2016-01-01", periods=1500, seed=42):
    """Create deterministic bus/rail counts with trend + weekly seasonality."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=periods, freq="D")
    t = np.arange(periods, dtype=float)
    weekday = dates.dayofweek.to_numpy()
    # Weekdays have stronger demand; Saturdays and Sundays/holidays are lower.
    day_factor = np.where(weekday < 5, 1.0, np.where(weekday == 5, 0.68, 0.48))
    trend = 1.0 + 0.00012 * t + 0.035 * np.sin(2 * np.pi * t / 365.25)
    bus = 720_000 * day_factor * trend + rng.normal(0, 22_000, periods)
    rail = 510_000 * day_factor * trend + rng.normal(0, 17_000, periods)
    return pd.DataFrame({"day_type": np.where(weekday < 5, "W", np.where(weekday == 5, "A", "U")),
                         "bus": np.maximum(bus, 0).round().astype(int),
                         "rail": np.maximum(rail, 0).round().astype(int)}, index=dates)


def load_ridership(path: str | Path | None = None, allow_synthetic: bool = True):
    """Load and normalize the book's CTA CSV; return (DataFrame, source_label)."""
    path = Path(path) if path else CTA_CSV
    if path.exists():
        df = pd.read_csv(path, parse_dates=["service_date"] if "service_date" in pd.read_csv(path, nrows=0).columns else None)
        # The book's file uses service_date, day_type, bus, rail, total.
        rename = {"service_date": "date", "date": "date", "day_type": "day_type"}
        df = df.rename(columns=rename)
        required = {"date", "bus", "rail"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CTA CSV is missing required columns: {sorted(missing)}")
        df["date"] = pd.to_datetime(df["date"])
        keep = [c for c in ["day_type", "bus", "rail"] if c in df.columns]
        df = df[["date"] + keep].sort_values("date").set_index("date")
        df = df[~df.index.duplicated(keep="first")]
        df = df.asfreq("D")
        df[["bus", "rail"]] = df[["bus", "rail"]].interpolate(limit_direction="both")
        if "day_type" not in df:
            wd = df.index.dayofweek
            df["day_type"] = np.where(wd < 5, "W", np.where(wd == 5, "A", "U"))
        return df, f"CTA CSV: {path}"
    if not allow_synthetic:
        raise FileNotFoundError(f"Dataset not found: {path}")
    print(f"[INFO] {path} not found. Using deterministic synthetic ridership data instead.")
    print("[INFO] Synthetic results are for pipeline practice, not a reproduction of the book's CTA metrics.")
    return make_synthetic_ridership(), "synthetic demonstration data"


def chronological_split(series: pd.Series, train_end="2018-12-31", valid_end="2019-05-31"):
    """Use the book's 2016-2018 / 2019 Jan-May / later split when possible.

    If the supplied data do not cover those dates, use chronological 70/15/15.
    """
    s = series.dropna().sort_index()
    if s.index.min() <= pd.Timestamp("2016-01-01") and s.index.max() >= pd.Timestamp("2019-06-01"):
        return (s.loc["2016-01-01":train_end], s.loc["2019-01-01":valid_end],
                s.loc["2019-06-01":])
    n = len(s)
    a, b = int(n * .70), int(n * .85)
    return s.iloc[:a], s.iloc[a:b], s.iloc[b:]


def make_windows(values, seq_length=56, horizon=1):
    """NumPy helper: X=[N, sequence, features], y=[N, horizon]."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    X, y = [], []
    for start in range(len(values) - seq_length - horizon + 1):
        X.append(values[start:start + seq_length])
        y.append(values[start + seq_length:start + seq_length + horizon])
    if not X:
        raise ValueError("Not enough samples for seq_length + horizon")
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def require_tensorflow():
    try:
        import tensorflow as tf
        return tf
    except ImportError as exc:
        raise SystemExit("TensorFlow is required for this lab. Install it with: pip install -r requirements.txt") from exc
