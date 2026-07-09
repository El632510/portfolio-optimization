import matplotlib.pyplot as plt
import seaborn as sns


def plot_efficient_frontier(frontier_df, expected_returns, cov_matrix,
                             max_sharpe_weights, min_vol_weights, save_path=None):
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.plot(frontier_df["volatility"], frontier_df["target_return"],
            color="#1f77b4", linewidth=2, label="Efficient Frontier")

    max_sharpe_return = (max_sharpe_weights * expected_returns).sum()
    max_sharpe_vol = (max_sharpe_weights @ cov_matrix.values @ max_sharpe_weights) ** 0.5
    ax.scatter(max_sharpe_vol, max_sharpe_return, color="#d62728", marker="*", s=300,
               label="Max Sharpe (Tangency)", zorder=5)

    min_vol_return = (min_vol_weights * expected_returns).sum()
    min_vol_vol = (min_vol_weights @ cov_matrix.values @ min_vol_weights) ** 0.5
    ax.scatter(min_vol_vol, min_vol_return, color="#2ca02c", marker="D", s=150,
               label="Min Volatility", zorder=5)

    for ticker, ret in expected_returns.items():
        vol = cov_matrix.loc[ticker, ticker] ** 0.5
        ax.scatter(vol, ret, color="#7f7f7f", marker="o", s=80)
        ax.annotate(ticker, (vol, ret), textcoords="offset points", xytext=(6, 6))

    ax.set_xlabel("Volatility (Annualized Std. Dev.)")
    ax.set_ylabel("Expected Annual Return")
    ax.set_title("Efficient Frontier — TSLA / BND / SPY")
    ax.legend(loc="best", frameon=False)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_covariance_heatmap(cov_matrix, save_path=None):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cov_matrix, annot=True, fmt=".4f", cmap="coolwarm", center=0,
                square=True, ax=ax, cbar_kws={"label": "Annualized Covariance"})
    ax.set_title("Covariance Matrix — Annualized Daily Returns")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
