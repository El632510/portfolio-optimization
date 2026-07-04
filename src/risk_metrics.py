"""
risk_metrics.py
Value at Risk (historical & parametric) and annualized Sharpe Ratio.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def calculate_var(returns, confidence_level=0.95):
    """
    Historical (empirical) Value at Risk, returned as a positive loss threshold.
    e.g. VaR_95 = 0.03 -> 5% chance of losing more than 3% in a day.
    """
    returns = returns.dropna()
    percentile = (1 - confidence_level) * 100
    return -np.percentile(returns, percentile)


def calculate_parametric_var(returns, confidence_level=0.95):
    """Parametric (variance-covariance) VaR assuming normally distributed returns."""
    returns = returns.dropna()
    mu, sigma = returns.mean(), returns.std()
    z = norm.ppf(1 - confidence_level)
    return -(mu + z * sigma)


def calculate_sharpe_ratio(returns, risk_free_rate_annual=0.02, periods_per_year=252):
    """Annualized historical Sharpe Ratio."""
    returns = returns.dropna()
    daily_rf = risk_free_rate_annual / periods_per_year
    excess_returns = returns - daily_rf
    return (excess_returns.mean() / excess_returns.std()) * np.sqrt(periods_per_year)


def compute_risk_table(clean_data, return_col="Daily_Return",
                        confidence_level=0.95, risk_free_rate_annual=0.02,
                        periods_per_year=252):
    """Build a summary risk-metrics table across all tickers."""
    rows = {}
    for ticker, df in clean_data.items():
        returns = df[return_col]
        rows[ticker] = {
            f"Historical VaR ({int(confidence_level*100)}%, daily)":
                calculate_var(returns, confidence_level),
            f"Parametric VaR ({int(confidence_level*100)}%, daily)":
                calculate_parametric_var(returns, confidence_level),
            "Annualized Return": returns.mean() * periods_per_year,
            "Annualized Volatility": returns.std() * np.sqrt(periods_per_year),
            "Sharpe Ratio (annualized)":
                calculate_sharpe_ratio(returns, risk_free_rate_annual, periods_per_year),
        }
    return pd.DataFrame(rows).T
