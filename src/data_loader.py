"""
data_loader.py
Fetch historical OHLCV data for a list of tickers via yfinance.
"""

import pandas as pd
import yfinance as yf


def fetch_data(tickers, start, end):
    """
    Fetch daily OHLCV data for a list of tickers via yfinance.

    Parameters
    ----------
    tickers : list[str]
    start, end : str ("YYYY-MM-DD")

    Returns
    -------
    dict[str, pd.DataFrame]
    """
    data = {}
    for ticker in tickers:
        df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)

        if df.empty:
            raise ValueError(f"No data returned for {ticker}. Check ticker/date range/connection.")

        # yfinance sometimes returns MultiIndex columns for a single ticker
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.index = pd.to_datetime(df.index)
        df.index.name = "Date"
        data[ticker] = df
    return data


def combine_long_format(data_dict):
    """Combine a {ticker: DataFrame} dict into one long-format DataFrame with a Ticker column."""
    combined = pd.concat(data_dict, names=["Ticker", "Date"])
    return combined.reset_index()
