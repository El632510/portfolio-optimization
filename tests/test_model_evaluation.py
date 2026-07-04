import numpy as np
import pandas as pd
import pytest

from src.model_evaluation import (
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
    evaluate_forecast,
    build_comparison_table,
    comparison_table_to_markdown,
)


def test_mae_known_values():
    y_true = [10, 20, 30]
    y_pred = [12, 18, 33]
    # |2| + |2| + |3| = 7 / 3 = 2.333...
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(7 / 3)


def test_rmse_known_values():
    y_true = [0, 0, 0]
    y_pred = [3, 4, 0]
    # sqrt((9 + 16 + 0) / 3) = sqrt(25/3)
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(np.sqrt(25 / 3))


def test_mape_known_values():
    y_true = [100, 200]
    y_pred = [110, 180]
    # (|10|/100 + |20|/200) / 2 * 100 = (0.10 + 0.10)/2 * 100 = 10.0
    assert mean_absolute_percentage_error(y_true, y_pred) == pytest.approx(10.0)


def test_mape_raises_on_all_zero_true():
    with pytest.raises(ValueError, match="undefined"):
        mean_absolute_percentage_error([0, 0], [1, 1])


def test_evaluate_forecast_with_series_aligns_by_index():
    dates = pd.bdate_range("2025-01-01", periods=5)
    y_true = pd.Series([100, 101, 102, 103, 104], index=dates)
    y_pred = pd.Series([99, 101, 103, 103, 105], index=dates)

    result = evaluate_forecast(y_true, y_pred, "TestModel")
    assert result["Model"] == "TestModel"
    assert result["MAE"] > 0
    assert result["RMSE"] > 0
    assert result["MAPE (%)"] > 0


def test_evaluate_forecast_perfect_prediction_is_zero_error():
    dates = pd.bdate_range("2025-01-01", periods=5)
    y_true = pd.Series([100, 101, 102, 103, 104], index=dates)
    result = evaluate_forecast(y_true, y_true.copy(), "PerfectModel")
    assert result["MAE"] == pytest.approx(0.0)
    assert result["RMSE"] == pytest.approx(0.0)
    assert result["MAPE (%)"] == pytest.approx(0.0)


def test_evaluate_forecast_mismatched_length_raises():
    with pytest.raises(ValueError, match="same length"):
        evaluate_forecast(np.array([1, 2, 3]), np.array([1, 2]), "BadModel")


def test_build_comparison_table_sorted_by_rmse():
    dates = pd.bdate_range("2025-01-01", periods=10)
    y_true = pd.Series(np.linspace(100, 110, 10), index=dates)
    good_forecast = y_true + 0.1
    bad_forecast = y_true + 5.0

    table = build_comparison_table(y_true, {"Bad": bad_forecast, "Good": good_forecast})
    assert list(table.index) == ["Good", "Bad"]  # best (lowest RMSE) first
    assert set(table.columns) == {"MAE", "RMSE", "MAPE (%)"}


def test_comparison_table_to_markdown_produces_string():
    dates = pd.bdate_range("2025-01-01", periods=10)
    y_true = pd.Series(np.linspace(100, 110, 10), index=dates)
    forecast = y_true + 0.5
    table = build_comparison_table(y_true, {"ModelA": forecast})
    md = comparison_table_to_markdown(table)
    assert isinstance(md, str)
    assert "ModelA" in md
    assert "MAE" in md
