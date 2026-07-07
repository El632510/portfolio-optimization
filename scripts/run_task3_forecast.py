import sys
sys.path.append("src")

import pandas as pd
from future_forecast import (
    load_artifacts, generate_future_trading_dates,
    iterative_mc_forecast, summarize_forecast_paths,
    LOOKBACK, FORECAST_HORIZON,
)
from plot_forecast import plot_tsla_forecast


def main():
    tsla = pd.read_csv("data/processed/TSLA_processed.csv", parse_dates=["Date"], index_col="Date")
    train = tsla.loc[:"2024-12-31", "Adj Close"]
    test = tsla.loc["2025-01-01":, "Adj Close"]

    model, scaler = load_artifacts("models/lstm_tsla.keras", "models/lstm_scaler.pkl")
    test_pred = pd.read_csv("data/processed/lstm_test_predictions.csv", index_col=0, parse_dates=True)["prediction"]

    last_window = tsla["Adj Close"].values[-LOOKBACK:]
    future_dates = generate_future_trading_dates(tsla.index[-1], FORECAST_HORIZON)
    paths = iterative_mc_forecast(model, last_window, scaler, FORECAST_HORIZON)
    forecast_df = summarize_forecast_paths(paths, future_dates)

    forecast_df.to_csv("data/processed/tsla_future_forecast.csv")
    plot_tsla_forecast(train, test, test_pred, forecast_df, save_path="reports/figures/tsla_forecast_9mo.png")

    w0 = forecast_df["upper_95"].iloc[0] - forecast_df["lower_95"].iloc[0]
    w1 = forecast_df["upper_95"].iloc[-1] - forecast_df["lower_95"].iloc[-1]
    print(f"CI width day 1: {w0:.2f} | CI width day {FORECAST_HORIZON}: {w1:.2f} | expansion: {w1/w0:.2f}x")


if __name__ == "__main__":
    main()
