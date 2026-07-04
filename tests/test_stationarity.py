import numpy as np
import pandas as pd

from src.stationarity import adf_test, run_adf_battery


def test_adf_detects_stationary_series():
    np.random.seed(42)
    stationary = pd.Series(np.random.normal(0, 1, 500))
    result = adf_test(stationary, "synthetic_stationary")
    assert result["p-value"] < 0.05
    assert result["Stationary (p<alpha)"] is True


def test_adf_detects_non_stationary_series():
    np.random.seed(42)
    random_walk = pd.Series(np.cumsum(np.random.normal(0, 1, 500)))
    result = adf_test(random_walk, "synthetic_random_walk")
    assert result["Stationary (p<alpha)"] is False


def test_run_adf_battery_returns_two_rows_per_ticker():
    np.random.seed(0)
    dates = pd.bdate_range("2023-01-01", periods=300)
    prices = pd.Series(np.cumsum(np.random.normal(0, 1, 300)) + 100, index=dates)
    returns = prices.pct_change().dropna()

    df = pd.DataFrame({"Adj Close": prices})
    df["Daily_Return"] = prices.pct_change()
    df = df.dropna()

    data = {"AAA": df}
    result_df = run_adf_battery(data)
    assert result_df.shape[0] == 2  # price row + return row
