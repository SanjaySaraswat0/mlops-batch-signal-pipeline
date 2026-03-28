"""
generate_data.py
Generates data.csv with 10,000 rows of realistic OHLCV data.
Run once: python generate_data.py
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

n = 10_000
start_price = 100.0
start_date = datetime(2020, 1, 2)

# Geometric Brownian Motion for close price
returns = np.random.normal(loc=0.0001, scale=0.01, size=n)
close = start_price * np.exp(np.cumsum(returns))

# Construct OHLCV around close
spread = close * np.random.uniform(0.001, 0.005, size=n)
high   = close + spread * np.random.uniform(0.5, 1.5, size=n)
low    = close - spread * np.random.uniform(0.5, 1.5, size=n)
open_  = low   + (high - low) * np.random.uniform(0, 1, size=n)
volume = np.random.randint(100_000, 10_000_000, size=n)

dates = [start_date + timedelta(days=i) for i in range(n)]

df = pd.DataFrame({
    "date":   [d.strftime("%Y-%m-%d") for d in dates],
    "open":   np.round(open_, 4),
    "high":   np.round(high,  4),
    "low":    np.round(low,   4),
    "close":  np.round(close, 4),
    "volume": volume,
})

df.to_csv("data.csv", index=False)
print(f"Generated data.csv with {len(df)} rows.")
print(df.head())
