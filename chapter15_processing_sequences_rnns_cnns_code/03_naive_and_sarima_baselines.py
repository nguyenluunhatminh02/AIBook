"""Naive weekly forecast and SARIMA baseline (Statsmodels)."""
from common import load_ridership
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


df, source = load_ridership()
rail = df["rail"].astype(float).asfreq("D").interpolate()
# Use a held-out tail for a reproducible local comparison.
holdout = min(30, max(7, len(rail) // 10))
train, test = rail.iloc[:-holdout], rail.iloc[-holdout:]

# Weekly seasonal naive baseline: forecast from the same weekday one week ago.
naive_pred = rail.shift(7).loc[test.index].to_numpy()
naive_mae = np.mean(np.abs(test.to_numpy() - naive_pred))
print("Source:", source)
print(f"Weekly naive MAE ({len(test)} days): {naive_mae:,.2f}")

# Book-style SARIMA specification: ARIMA(1,0,0) plus seasonal (0,1,1,7).
try:
    fitted = ARIMA(train, order=(1, 0, 0), seasonal_order=(0, 1, 1, 7),
                   enforce_stationarity=False, enforce_invertibility=False).fit()
    pred = np.asarray(fitted.forecast(steps=len(test)))
    sarima_mae = np.mean(np.abs(test.to_numpy() - pred))
    print(f"SARIMA(1,0,0) x (0,1,1,7) MAE: {sarima_mae:,.2f}")
    print("First five actual:", test.to_numpy()[:5].round(1))
    print("First five SARIMA:", pred[:5].round(1))
except Exception as exc:
    print("SARIMA fitting failed for this data/runtime:", repr(exc))
    print("The naive baseline above still ran.")
