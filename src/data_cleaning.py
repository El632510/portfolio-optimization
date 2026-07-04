"""
data_cleaning.py
Time-based reindexing, interpolation, dtype handling, and return calculation.
"""

import numpy as np
import pandas as pd


def clean_series(df):
    """
    Reindex to a full business-day calendar and time-interpolate any gaps.
    Ensures ascending chronological order, no duplicate dates, and correct dtypes.
    """
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]

    full_range = pd.bdate_range(df.index.min(), df.index.max())
    df = df.reindex(full_range)
    df.index.name = "Date"

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="time").ffill().bfill()
    df[numeric_cols] = df[numeric_cols].astype(float)

    if "Volume" in df.columns:
        df["Volume"] = df["Volume"].round().astype("int64")

    return df


def add_returns(df, price_col="Adj Close"):
    """Add simple daily return and log return columns; drops the first NaN row."""
    df = df.copy()
    df["Daily_Return"] = df[price_col].pct_change()
    df["Log_Return"] = np.log(df[price_col] / df[price_col].shift(1))
    df = df.dropna(subset=["Daily_Return"])
    return df


def clean_and_prepare(data_dict, price_col="Adj Close"):
    """Apply clean_series + add_returns to every ticker in a {ticker: df} dict."""
    prepared = {}
    for ticker, df in data_dict.items():
        cleaned = clean_series(df)
        prepared[ticker] = add_returns(cleaned, price_col=price_col)
    return prepared
