
import numpy as np
import pandas as pd
import sys
sys.path.append("src")
from future_forecast import generate_future_trading_dates, summarize_forecast_paths


def test_generate_future_trading_dates_excludes_weekends():
    dates = generate_future_trading_dates(pd.Timestamp("2026-06-30"), 10)
    assert len(dates) == 10
    assert all(d.dayofweek < 5 for d in dates)


def test_summarize_forecast_paths_bounds_order():
    dates = pd.bdate_range("2026-07-01", periods=5)
    paths = np.random.normal(loc=250, scale=10, size=(500, 5))
    result = summarize_forecast_paths(paths, dates)
    assert (result["lower_95"] <= result["forecast"]).all()
    assert (result["forecast"] <= result["upper_95"]).all()


def test_ci_width_expands_with_horizon():
    dates = pd.bdate_range("2026-07-01", periods=100)
    rng = np.random.default_rng(42)
    steps = rng.normal(0, 1, size=(300, 100)).cumsum(axis=1)
    paths = 250 + steps
    result = summarize_forecast_paths(paths, dates)
    width = result["upper_95"] - result["lower_95"]
    assert width.iloc[-1] > width.iloc[0]