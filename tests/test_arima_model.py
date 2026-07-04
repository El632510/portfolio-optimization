import numpy as np
import pandas as pd
import pytest

from src.arima_model import (
    find_optimal_order,
    ljung_box_diagnostics,
    forecast_arima,
    run_arima_pipeline,
)


def make_ar1_series(n=400, seed=7):
    """Synthetic AR(1) process: well-approximated by a low-order ARIMA model."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.7 * x[t - 1] + rng.normal(0, 1)
    return pd.Series(x + 100, index=dates, name="value")


def test_find_optimal_order_returns_valid_order():
    series = make_ar1_series()
    model, summary = find_optimal_order(series, max_p=3, max_d=1, max_q=3)
    assert isinstance(summary["order"], tuple)
    assert len(summary["order"]) == 3
    assert np.isfinite(summary["aic"])


def test_ljung_box_diagnostics_returns_expected_columns():
    series = make_ar1_series()
    model, _ = find_optimal_order(series, max_p=3, max_d=1, max_q=3)
    lb_df = ljung_box_diagnostics(model)
    assert "lb_pvalue" in lb_df.columns
    assert "white_noise_residuals" in lb_df.columns
    assert lb_df["lb_pvalue"].between(0, 1).all()


def test_forecast_arima_returns_correct_shape():
    series = make_ar1_series()
    model, _ = find_optimal_order(series, max_p=3, max_d=1, max_q=3)
    forecast, conf_int = forecast_arima(model, n_periods=20)
    assert forecast.shape == (20,)
    assert conf_int.shape == (20, 2)
    assert (conf_int[:, 0] <= conf_int[:, 1]).all()


def test_run_arima_pipeline_end_to_end():
    full_series = make_ar1_series(n=400)
    train_series = full_series.iloc[:350]
    test_series = full_series.iloc[350:]

    result = run_arima_pipeline(train_series, test_series, max_p=3, max_d=1, max_q=3)

    assert result["forecast"].index.equals(test_series.index)
    assert result["conf_int_lower"].index.equals(test_series.index)
    assert (result["conf_int_lower"].values <= result["conf_int_upper"].values).all()
    assert "order" in result["order_summary"]


def test_run_arima_pipeline_raises_on_leakage():
    full_series = make_ar1_series(n=400)
    train_series = full_series.iloc[:350]
    test_series = full_series.iloc[340:]  # overlaps with train

    with pytest.raises(ValueError, match="leakage"):
        run_arima_pipeline(train_series, test_series, max_p=2, max_d=1, max_q=2)
