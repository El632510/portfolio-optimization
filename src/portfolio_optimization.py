"""
portfolio_optimization.py
Modern Portfolio Theory (Markowitz mean-variance) optimization for
TSLA / BND / SPY.

Expected return convention:
- TSLA: CAGR derived from the Task 3 LSTM MC-dropout median forecast path
  (day-1 forecast price to day-126 forecast price), annualized over 252
  trading days.
- BND, SPY: historical mean daily simple return (Daily_Return column from
  data_cleaning.add_returns), annualized as mean * 252.

Covariance convention:
- Computed on historical daily simple returns (Daily_Return), aligned
  across all three tickers on common dates, annualized as cov * 252.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def load_historical_returns(tickers, data_dir="data/processed"):
    """
    Load Daily_Return series for each ticker from its *_processed.csv file
    and align them into a single wide-format DataFrame on common dates.

    Parameters
    ----------
    tickers : list[str]
        e.g. ["TSLA", "BND", "SPY"]
    data_dir : str
        Directory containing "{ticker}_processed.csv" files.

    Returns
    -------
    pd.DataFrame
        Columns are tickers, index is Date, values are Daily_Return.
        Inner-joined on dates present across all tickers.
    """
    series = {}
    for ticker in tickers:
        path = f"{data_dir}/{ticker}_processed.csv"
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        series[ticker] = df["Daily_Return"]

    returns_df = pd.concat(series, axis=1, join="inner")
    return returns_df


def historical_annual_return(daily_returns):
    """Annualize a historical mean daily simple return."""
    return daily_returns.mean() * TRADING_DAYS


def tsla_forecast_annual_return(forecast_csv_path="data/processed/tsla_future_forecast.csv"):
    """
    Derive TSLA's expected annual return as CAGR between the first and last
    rows of the Task 3 median forecast path, annualized over 252 trading
    days per the number of trading-day periods elapsed.

    Returns
    -------
    float
    """
    forecast_df = pd.read_csv(forecast_csv_path, parse_dates=["date"])
    price_start = forecast_df["forecast"].iloc[0]
    price_end = forecast_df["forecast"].iloc[-1]
    n_periods = len(forecast_df) - 1

    cagr = (price_end / price_start) ** (TRADING_DAYS / n_periods) - 1
    return cagr


def build_expected_returns_vector(returns_df, tsla_annual_return):
    """
    Assemble the expected-returns vector: TSLA from the forecast-derived
    CAGR, BND/SPY from historical annualized mean daily return.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Output of load_historical_returns, columns include "BND", "SPY".
    tsla_annual_return : float
        Output of tsla_forecast_annual_return.

    Returns
    -------
    pd.Series indexed to match returns_df.columns order.
    """
    expected = {}
    for ticker in returns_df.columns:
        if ticker == "TSLA":
            expected[ticker] = tsla_annual_return
        else:
            expected[ticker] = historical_annual_return(returns_df[ticker])
    return pd.Series(expected)[returns_df.columns]


def annualized_covariance(returns_df):
    """Annualized covariance matrix from historical daily returns."""
    return returns_df.cov() * TRADING_DAYS


def portfolio_performance(weights, expected_returns, cov_matrix):
    port_return = np.dot(weights, expected_returns)
    port_vol = np.sqrt(weights @ cov_matrix.values @ weights)
    sharpe = port_return / port_vol if port_vol > 0 else 0.0
    return port_return, port_vol, sharpe


def _negative_sharpe(weights, expected_returns, cov_matrix):
    _, _, sharpe = portfolio_performance(weights, expected_returns, cov_matrix)
    return -sharpe


def _portfolio_volatility(weights, expected_returns, cov_matrix):
    _, vol, _ = portfolio_performance(weights, expected_returns, cov_matrix)
    return vol


def _base_constraints(n_assets):
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    x0 = np.repeat(1.0 / n_assets, n_assets)
    return bounds, constraints, x0


def max_sharpe_portfolio(expected_returns, cov_matrix):
    n_assets = len(expected_returns)
    bounds, constraints, x0 = _base_constraints(n_assets)
    result = minimize(
        _negative_sharpe, x0, args=(expected_returns, cov_matrix),
        method="SLSQP", bounds=bounds, constraints=constraints,
    )
    return result.x


def min_volatility_portfolio(expected_returns, cov_matrix):
    n_assets = len(expected_returns)
    bounds, constraints, x0 = _base_constraints(n_assets)
    result = minimize(
        _portfolio_volatility, x0, args=(expected_returns, cov_matrix),
        method="SLSQP", bounds=bounds, constraints=constraints,
    )
    return result.x


def efficient_frontier(expected_returns, cov_matrix, n_points=50):
    """
    Trace the efficient frontier by minimizing volatility for a range of
    target returns spanning the min-volatility portfolio's return to the
    maximum individual asset return.

    Returns
    -------
    pd.DataFrame with columns ["target_return", "volatility"]
    """
    n_assets = len(expected_returns)
    bounds = tuple((0.0, 1.0) for _ in range(n_assets))
    x0 = np.repeat(1.0 / n_assets, n_assets)

    min_vol_weights = min_volatility_portfolio(expected_returns, cov_matrix)
    min_return = np.dot(min_vol_weights, expected_returns)
    max_return = expected_returns.max()

    target_returns = np.linspace(min_return, max_return, n_points)
    volatilities = []

    for target in target_returns:
        constraints = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=target: np.dot(w, expected_returns) - t},
        )
        result = minimize(
            _portfolio_volatility, x0, args=(expected_returns, cov_matrix),
            method="SLSQP", bounds=bounds, constraints=constraints,
        )
        volatilities.append(result.fun if result.success else np.nan)

    frontier_df = pd.DataFrame({"target_return": target_returns, "volatility": volatilities})
    return frontier_df.dropna()
