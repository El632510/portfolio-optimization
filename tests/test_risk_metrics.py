import numpy as np
import pandas as pd

from src.risk_metrics import (
    calculate_var,
    calculate_parametric_var,
    calculate_sharpe_ratio,
    compute_risk_table,
)


def test_calculate_var_known_distribution():
    np.random.seed(1)
    returns = pd.Series(np.random.normal(0, 0.02, 10000))
    var_95 = calculate_var(returns, 0.95)
    # For N(0, 0.02), the theoretical 95% VaR is ~1.645 * 0.02 ≈ 0.0329
    assert 0.025 < var_95 < 0.04


def test_parametric_var_close_to_historical_for_normal_data():
    np.random.seed(1)
    returns = pd.Series(np.random.normal(0, 0.02, 10000))
    hist = calculate_var(returns, 0.95)
    param = calculate_parametric_var(returns, 0.95)
    assert abs(hist - param) < 0.01


def test_sharpe_ratio_positive_for_upward_drift():
    np.random.seed(2)
    returns = pd.Series(np.random.normal(0.001, 0.01, 500))  # positive drift
    sharpe = calculate_sharpe_ratio(returns, risk_free_rate_annual=0.0)
    assert sharpe > 0


def test_sharpe_ratio_negative_for_downward_drift():
    np.random.seed(2)
    returns = pd.Series(np.random.normal(-0.001, 0.01, 500))  # negative drift
    sharpe = calculate_sharpe_ratio(returns, risk_free_rate_annual=0.0)
    assert sharpe < 0


def test_compute_risk_table_shape_and_columns():
    np.random.seed(3)
    data = {
        "AAA": pd.DataFrame({"Daily_Return": np.random.normal(0, 0.01, 300)}),
        "BBB": pd.DataFrame({"Daily_Return": np.random.normal(0, 0.02, 300)}),
    }
    table = compute_risk_table(data)
    assert list(table.index) == ["AAA", "BBB"]
    assert "Sharpe Ratio (annualized)" in table.columns
