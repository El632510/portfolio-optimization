import sys
sys.path.append("src")

import pandas as pd
from portfolio_optimization import load_historical_returns
from backtesting import (
    slice_backtest_window, load_target_weights,
    simulate_rebalanced_portfolio, compute_performance_metrics,
)
from plot_backtest import plot_cumulative_returns

TICKERS = ["TSLA", "BND", "SPY"]
SUMMARY_CSV = "data/processed/task4_portfolio_summary.csv"


def main():
    returns_df = load_historical_returns(TICKERS)
    backtest_returns = slice_backtest_window(returns_df)

    strategy_weights = load_target_weights(SUMMARY_CSV, "max_sharpe", TICKERS)
    benchmark_weights = pd.Series({"TSLA": 0.0, "BND": 0.40, "SPY": 0.60})[TICKERS]

    strategy_values = simulate_rebalanced_portfolio(backtest_returns, strategy_weights)
    benchmark_values = simulate_rebalanced_portfolio(backtest_returns, benchmark_weights)

    strategy_metrics = compute_performance_metrics(strategy_values)
    benchmark_metrics = compute_performance_metrics(benchmark_values)

    results = pd.DataFrame({"strategy": strategy_metrics, "benchmark": benchmark_metrics}).T
    results.to_csv("data/processed/task5_backtest_metrics.csv")

    plot_cumulative_returns(strategy_values, benchmark_values,
                             save_path="reports/figures/task5_cumulative_returns.png")

    print("Strategy weights used (Max Sharpe):")
    print(strategy_weights)
    print("\nBenchmark weights (60/40 SPY/BND):")
    print(benchmark_weights)
    print("\nPerformance comparison:")
    print(results)


if __name__ == "__main__":
    main()
