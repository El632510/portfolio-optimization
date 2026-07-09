"""
backtesting.py
Monthly-rebalanced portfolio simulation and performance evaluation against
a passive 60/40 SPY/BND benchmark.

Backtest window: 2025-01-01 through 2026-06-30, matching the Task 2
chronological test split — this data was never used to train the LSTM,
ARIMA, or to derive the Task 4 expected-returns/covariance inputs.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252
BACKTEST_START = "2025-01-01"
BACKTEST_END = "2026-06-30"


def slice_backtest_window(returns_df, start=BACKTEST_START, end=BACKTEST_END):
    return returns_df.loc[start:end]


def load_target_weights(summary_csv_path, portfolio_label, asset_order):
    summary = pd.read_csv(summary_csv_path, index_col=0)
    weights = summary.loc[portfolio_label, asset_order]
    return weights.astype(float)


def simulate_rebalanced_portfolio(returns_df, target_weights, rebalance_freq="M"):
    assets = target_weights.index
    asset_returns = returns_df[assets]

    portfolio_value = 1.0
    holdings = target_weights * portfolio_value
    current_period = None
    values = []

    for date, daily_returns in asset_returns.iterrows():
        period = date.to_period(rebalance_freq)
        if period != current_period:
            portfolio_value = holdings.sum()
            holdings = target_weights * portfolio_value
            current_period = period
        holdings = holdings * (1 + daily_returns)
        values.append(holdings.sum())

    return pd.Series(values, index=asset_returns.index, name="portfolio_value")


def compute_performance_metrics(portfolio_values, risk_free_rate=0.0):
    daily_returns = portfolio_values.pct_change().dropna()

    total_return = portfolio_values.iloc[-1] / portfolio_values.iloc[0] - 1
    n_years = len(daily_returns) / TRADING_DAYS
    annualized_return = (1 + total_return) ** (1 / n_years) - 1
    annualized_vol = daily_returns.std() * np.sqrt(TRADING_DAYS)
    sharpe_ratio = (annualized_return - risk_free_rate) / annualized_vol if annualized_vol > 0 else np.nan

    running_max = portfolio_values.cummax()
    drawdown = portfolio_values / running_max - 1
    max_drawdown = drawdown.min()

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown": max_drawdown,
    }
