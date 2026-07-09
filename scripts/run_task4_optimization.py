import sys
sys.path.append("src")

import pandas as pd
from portfolio_optimization import (
    load_historical_returns, tsla_forecast_annual_return,
    build_expected_returns_vector, annualized_covariance,
    max_sharpe_portfolio, min_volatility_portfolio,
    efficient_frontier, portfolio_performance,
)
from plot_portfolio import plot_efficient_frontier, plot_covariance_heatmap

TICKERS = ["TSLA", "BND", "SPY"]


def main():
    returns_df = load_historical_returns(TICKERS)
    tsla_annual_return = tsla_forecast_annual_return()
    expected_returns = build_expected_returns_vector(returns_df, tsla_annual_return)
    cov_matrix = annualized_covariance(returns_df)

    max_sharpe_weights = max_sharpe_portfolio(expected_returns, cov_matrix)
    min_vol_weights = min_volatility_portfolio(expected_returns, cov_matrix)
    frontier_df = efficient_frontier(expected_returns, cov_matrix)

    max_sharpe_return, max_sharpe_vol, max_sharpe_ratio = portfolio_performance(
        max_sharpe_weights, expected_returns, cov_matrix
    )
    min_vol_return, min_vol_vol, min_vol_sharpe = portfolio_performance(
        min_vol_weights, expected_returns, cov_matrix
    )

    expected_returns.to_csv("data/processed/task4_expected_returns.csv")
    cov_matrix.to_csv("data/processed/task4_covariance_matrix.csv")
    frontier_df.to_csv("data/processed/task4_efficient_frontier.csv", index=False)

    summary = pd.DataFrame({
        "TSLA": [max_sharpe_weights[0], min_vol_weights[0]],
        "BND": [max_sharpe_weights[1], min_vol_weights[1]],
        "SPY": [max_sharpe_weights[2], min_vol_weights[2]],
        "expected_return": [max_sharpe_return, min_vol_return],
        "volatility": [max_sharpe_vol, min_vol_vol],
        "sharpe_ratio": [max_sharpe_ratio, min_vol_sharpe],
    }, index=["max_sharpe", "min_volatility"])
    summary.to_csv("data/processed/task4_portfolio_summary.csv")

    plot_covariance_heatmap(cov_matrix, save_path="reports/figures/task4_covariance_heatmap.png")
    plot_efficient_frontier(
        frontier_df, expected_returns, cov_matrix,
        max_sharpe_weights, min_vol_weights,
        save_path="reports/figures/task4_efficient_frontier.png",
    )

    print("Expected annual returns:")
    print(expected_returns)
    print("\nMax Sharpe portfolio weights (TSLA, BND, SPY):", max_sharpe_weights)
    print(f"  return={max_sharpe_return:.4f}  vol={max_sharpe_vol:.4f}  sharpe={max_sharpe_ratio:.4f}")
    print("\nMin Volatility portfolio weights (TSLA, BND, SPY):", min_vol_weights)
    print(f"  return={min_vol_return:.4f}  vol={min_vol_vol:.4f}  sharpe={min_vol_sharpe:.4f}")


if __name__ == "__main__":
    main()
