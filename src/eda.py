"""
eda.py
Summary statistics, outlier detection, and plotting helpers for EDA.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def summary_stats(clean_data, price_col="Adj Close", return_col="Daily_Return"):
    """Return a DataFrame of descriptive statistics for each ticker."""
    stats = {}
    for ticker, df in clean_data.items():
        stats[ticker] = {
            "Mean Close": df[price_col].mean(),
            "Std Close": df[price_col].std(),
            "Min Close": df[price_col].min(),
            "Max Close": df[price_col].max(),
            "Mean Daily Return": df[return_col].mean(),
            "Std Daily Return (Volatility)": df[return_col].std(),
            "Skew Daily Return": df[return_col].skew(),
            "Kurtosis Daily Return": df[return_col].kurtosis(),
        }
    return pd.DataFrame(stats).T


def detect_outliers(df, ticker, return_col="Daily_Return", z_thresh=3):
    """Flag daily returns beyond z_thresh standard deviations from the mean."""
    z_scores = (df[return_col] - df[return_col].mean()) / df[return_col].std()
    mask = z_scores.abs() > z_thresh
    outliers = df.loc[mask, [return_col]].copy()
    outliers["z_score"] = z_scores[mask]
    return outliers


def plot_closing_prices(clean_data, price_col="Adj Close", save_path=None):
    fig, axes = plt.subplots(len(clean_data), 1, figsize=(12, 4 * len(clean_data)), sharex=True)
    if len(clean_data) == 1:
        axes = [axes]
    for ax, (ticker, df) in zip(axes, clean_data.items()):
        ax.plot(df.index, df[price_col], label=ticker)
        ax.set_title(f"{ticker} — Adjusted Close Price")
        ax.set_ylabel("Price (USD)")
        ax.legend(loc="upper left")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig


def plot_daily_returns(clean_data, return_col="Daily_Return", save_path=None):
    fig, axes = plt.subplots(len(clean_data), 1, figsize=(12, 4 * len(clean_data)), sharex=True)
    if len(clean_data) == 1:
        axes = [axes]
    for ax, (ticker, df) in zip(axes, clean_data.items()):
        ax.plot(df.index, df[return_col], linewidth=0.6, label=f"{ticker} Daily Return")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"{ticker} — Daily Percentage Change")
        ax.legend(loc="upper left")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig


def plot_rolling_volatility(clean_data, price_col="Adj Close", return_col="Daily_Return",
                             window=30, save_path=None):
    fig, axes = plt.subplots(len(clean_data), 1, figsize=(12, 4 * len(clean_data)), sharex=True)
    if len(clean_data) == 1:
        axes = [axes]
    for ax, (ticker, df) in zip(axes, clean_data.items()):
        roll_mean = df[price_col].rolling(window).mean()
        roll_std = df[return_col].rolling(window).std()

        ax.plot(df.index, df[price_col], alpha=0.4, label="Adj Close")
        ax.plot(df.index, roll_mean, label=f"{window}D Rolling Mean", color="orange")
        ax2 = ax.twinx()
        ax2.plot(df.index, roll_std, color="red", alpha=0.5, label=f"{window}D Rolling Std (returns)")
        ax.set_title(f"{ticker} — Rolling Mean (Price) & Rolling Std (Volatility)")
        ax.legend(loc="upper left")
        ax2.legend(loc="upper right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    return fig
