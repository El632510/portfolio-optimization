import matplotlib.pyplot as plt


def plot_cumulative_returns(strategy_values, benchmark_values, save_path=None):
    fig, ax = plt.subplots(figsize=(12, 6))

    strategy_cumulative = strategy_values / strategy_values.iloc[0] - 1
    benchmark_cumulative = benchmark_values / benchmark_values.iloc[0] - 1

    ax.plot(strategy_cumulative.index, strategy_cumulative.values * 100,
            color="#1f77b4", linewidth=1.6, label="Optimized Strategy (Max Sharpe)")
    ax.plot(benchmark_cumulative.index, benchmark_cumulative.values * 100,
            color="#7f7f7f", linewidth=1.6, linestyle="--", label="Benchmark (60/40 SPY/BND)")

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_title("Backtest: Optimized Portfolio vs. 60/40 Benchmark (Jan 2025 – Jun 2026)")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
