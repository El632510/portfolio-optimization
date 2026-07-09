import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

LOOKBACK = 60
FORECAST_HORIZON = 189
MC_SAMPLES = 200


def load_artifacts(model_path, scaler_path):
    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def generate_future_trading_dates(last_date, n_periods):
    return pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n_periods)


def iterative_mc_forecast(model, last_window, scaler, n_steps, n_samples=MC_SAMPLES):
    scaled_seed = scaler.transform(last_window.reshape(-1, 1)).flatten()
    windows = np.tile(scaled_seed, (n_samples, 1))
    paths = np.zeros((n_samples, n_steps))

    for t in range(n_steps):
        x = windows[:, -LOOKBACK:].reshape(n_samples, LOOKBACK, 1)
        preds = model(x, training=True).numpy().flatten()
        paths[:, t] = preds
        windows = np.concatenate([windows, preds.reshape(-1, 1)], axis=1)

    return scaler.inverse_transform(paths.reshape(-1, 1)).reshape(n_samples, n_steps)


def summarize_forecast_paths(paths, dates, lower_pct=2.5, upper_pct=97.5):
    return pd.DataFrame({
        "date": dates,
        "forecast": np.median(paths, axis=0),
        "lower_95": np.percentile(paths, lower_pct, axis=0),
        "upper_95": np.percentile(paths, upper_pct, axis=0),
    }).set_index("date")
