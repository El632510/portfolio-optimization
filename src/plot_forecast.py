import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_tsla_forecast(train_close, test_close, test_pred, forecast_df, save_path=None):
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(train_close.index, train_close.values, color="#4a4a4a", linewidth=1, label="Historical (Train)")
    ax.plot(test_close.index, test_close.values, color="#1f77b4", linewidth=1.2, label="Historical (Test, Actual)")
    ax.plot(test_close.index, test_pred, color="#ff7f0e", linewidth=1.2, linestyle="--", label="Test Predictions (LSTM)")
    ax.plot(forecast_df.index, forecast_df["forecast"], color="#2ca02c", linewidth=1.5, label="Future Forecast")
    ax.fill_between(forecast_df.index, forecast_df["lower_95"], forecast_df["upper_95"],
                     color="#2ca02c", alpha=0.15, label="95% Confidence Band")

    ax.axvline(test_close.index[0], color="grey", linestyle=":", linewidth=1)
    ax.axvline(forecast_df.index[0], color="grey", linestyle=":", linewidth=1)
    ax.set_title("TSLA — Historical, Test Predictions, and 9-Month Forward Forecast")
    ax.set_ylabel("Adjusted Close ($)")
    ax.legend(loc="upper left", frameon=False)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
