"""
model_evaluation.py
Performance benchmarking for time series forecasts: MAE, RMSE, MAPE, and a
consolidated side-by-side comparison table across candidate models.
"""

import numpy as np
import pandas as pd


def mean_absolute_error(y_true, y_pred):
    """MAE = mean(|y_true - y_pred|), in the original target units (e.g. USD)."""
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true, y_pred):
    """RMSE = sqrt(mean((y_true - y_pred)^2)), penalizes large errors more than MAE."""
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mean_absolute_percentage_error(y_true, y_pred):
    """
    MAPE = mean(|y_true - y_pred| / |y_true|) * 100, expressed as a percentage.
    Rows where y_true == 0 are excluded to avoid division by zero (not
    expected for equity/bond closing prices, but guarded defensively).
    """
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")

    nonzero_mask = y_true != 0
    if not nonzero_mask.any():
        raise ValueError("All y_true values are zero; MAPE is undefined.")

    y_true_nz = y_true[nonzero_mask]
    y_pred_nz = y_pred[nonzero_mask]
    return float(np.mean(np.abs((y_true_nz - y_pred_nz) / y_true_nz)) * 100)


def evaluate_forecast(y_true, y_pred, model_name):
    """
    Compute MAE, RMSE, and MAPE for one model's forecast against ground
    truth, aligned by index if both are pandas Series.

    Parameters
    ----------
    y_true : pd.Series or np.ndarray
        Actual observed values over the test window.
    y_pred : pd.Series or np.ndarray
        Forecasted values over the same test window.
    model_name : str
        Label used as the row key in the resulting comparison table.

    Returns
    -------
    dict
        {"Model": model_name, "MAE": ..., "RMSE": ..., "MAPE (%)": ...}
    """
    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):
        aligned = pd.concat([y_true.rename("y_true"), y_pred.rename("y_pred")], axis=1).dropna()
        if len(aligned) == 0:
            raise ValueError(
                f"No overlapping, non-NaN index entries between y_true and y_pred "
                f"for model '{model_name}'. Check that both series share the same "
                "test-period DatetimeIndex."
            )
        y_true_arr = aligned["y_true"].values
        y_pred_arr = aligned["y_pred"].values
    else:
        y_true_arr = np.asarray(y_true, dtype="float64")
        y_pred_arr = np.asarray(y_pred, dtype="float64")
        if len(y_true_arr) != len(y_pred_arr):
            raise ValueError(
                f"y_true (len={len(y_true_arr)}) and y_pred (len={len(y_pred_arr)}) "
                f"must be the same length for model '{model_name}'."
            )

    return {
        "Model": model_name,
        "MAE": mean_absolute_error(y_true_arr, y_pred_arr),
        "RMSE": root_mean_squared_error(y_true_arr, y_pred_arr),
        "MAPE (%)": mean_absolute_percentage_error(y_true_arr, y_pred_arr),
    }


def build_comparison_table(y_true, forecasts_dict, round_digits=4):
    """
    Build a consolidated comparison table across multiple models' forecasts,
    evaluated against the same ground-truth test series.

    Parameters
    ----------
    y_true : pd.Series
        Actual observed test-window values.
    forecasts_dict : dict[str, pd.Series]
        Mapping of model name -> forecast series (e.g.
        {"ARIMA": arima_forecast, "LSTM": lstm_forecast}).
    round_digits : int
        Decimal places for display rounding.

    Returns
    -------
    pd.DataFrame
        Indexed by Model, columns [MAE, RMSE, MAPE (%)], sorted ascending
        by RMSE (best-performing model first).
    """
    rows = [evaluate_forecast(y_true, forecast, model_name)
            for model_name, forecast in forecasts_dict.items()]
    table = pd.DataFrame(rows).set_index("Model")
    table = table.sort_values("RMSE")
    return table.round(round_digits)


def comparison_table_to_markdown(comparison_table):
    """
    Render the comparison table as a clean Markdown table string, suitable
    for direct inclusion in an investment memo or README.

    Parameters
    ----------
    comparison_table : pd.DataFrame
        Output of build_comparison_table.

    Returns
    -------
    str
        Markdown-formatted table.
    """
    return comparison_table.to_markdown(floatfmt=".4f")
