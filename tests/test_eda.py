import numpy as np
import pandas as pd

from src.eda import summary_stats, detect_outliers


def make_returns_df(mean=0.0, std=0.01, n=500, seed=0):
    rng = np.random.default_rng(seed)
    prices = 100 + np.cumsum(rng.normal(0, 1, n))
    df = pd.DataFrame({"Adj Close": prices})
    df["Daily_Return"] = df["Adj Close"].pct_change()
    df = df.dropna()
    return df


def test_summary_stats_has_expected_columns():
    data = {"AAA": make_returns_df(), "BBB": make_returns_df(seed=1)}
    stats = summary_stats(data)
    expected_cols = {
        "Mean Close", "Std Close", "Min Close", "Max Close",
        "Mean Daily Return", "Std Daily Return (Volatility)",
        "Skew Daily Return", "Kurtosis Daily Return",
    }
    assert expected_cols.issubset(set(stats.columns))
    assert list(stats.index) == ["AAA", "BBB"]


def test_detect_outliers_flags_extreme_value():
    df = make_returns_df()
    # inject an obvious outlier
    df.iloc[10, df.columns.get_loc("Daily_Return")] = 0.9
    outliers = detect_outliers(df, "AAA", z_thresh=3)
    assert len(outliers) >= 1
    assert 0.9 in outliers["Daily_Return"].values


def test_detect_outliers_empty_when_no_extremes():
    np.random.seed(5)
    df = pd.DataFrame({"Daily_Return": np.random.normal(0, 0.001, 200)})
    outliers = detect_outliers(df, "AAA", z_thresh=10)
    assert outliers.empty
