"""Explore CTA ridership (or synthetic fallback), weekly seasonality and windows."""
from common import load_ridership, make_windows
import numpy as np
import matplotlib.pyplot as plt


df, source = load_ridership()
print("Source:", source)
print(df.head())
print("\nRows:", len(df), "Date range:", df.index.min(), "to", df.index.max())

fig, ax = plt.subplots(figsize=(11, 4))
df[["bus", "rail"]].tail(365).plot(ax=ax)
ax.set_title("Daily ridership – last 365 observations")
ax.set_ylabel("Passengers")
ax.grid(True)
fig.tight_layout()
fig.savefig("outputs/02_ridership_last_year.png", dpi=140)

weekly_diff = df[["bus", "rail"]].diff(7)
print("\nWeekly differencing sample (last 5):")
print(weekly_diff.tail())

series = df["rail"].to_numpy(dtype=np.float32)
X, y = make_windows(series, seq_length=56, horizon=1)
print("\nWindowed data:")
print("X shape:", X.shape, "[samples, time_steps, features]")
print("y shape:", y.shape, "[samples, horizon, features]")
print("First input window (first 5):", X[0, :5, 0])
print("First target:", y[0, 0, 0])
print("Saved plot: outputs/02_ridership_last_year.png")
