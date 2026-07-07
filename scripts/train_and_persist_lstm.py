import sys
sys.path.append("src")

import joblib
import pandas as pd
from train_test_split import chronological_split
from lstm_model import run_lstm_pipeline

TRAIN_START, TRAIN_END = "2015-01-01", "2024-12-31"
TEST_START, TEST_END = "2025-01-01", "2026-06-30"


def main():
    tsla = pd.read_csv("data/processed/TSLA_processed.csv", parse_dates=["Date"], index_col="Date")
    train_df, test_df = chronological_split(tsla, TRAIN_START, TRAIN_END, TEST_START, TEST_END)

    train_series = train_df["Adj Close"]
    test_series = test_df["Adj Close"]

    result = run_lstm_pipeline(train_series, test_series, verbose=1)

    result["model"].save("models/lstm_tsla.keras")
    joblib.dump(result["scaler"], "models/lstm_scaler.pkl")
    result["forecast"].rename("prediction").to_csv("data/processed/lstm_test_predictions.csv")

    print(f"Saved model to models/lstm_tsla.keras")
    print(f"Saved scaler to models/lstm_scaler.pkl")
    print(f"Saved {len(result['forecast'])} test predictions to data/processed/lstm_test_predictions.csv")


if __name__ == "__main__":
    main()
