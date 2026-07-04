"""
lstm_model.py
Deep learning (LSTM) forecasting pipeline for daily closing prices.

Key correctness guarantees enforced throughout this module:
1. MinMaxScaler is fit ONLY on the training partition. The test partition
   is transformed using the training-derived scaler parameters, never
   re-fit — fitting on test data would leak the test distribution's
   min/max into preprocessing and invalidate the evaluation.
2. Sequence windows are built using a strict lookback of the previous
   N trading days to predict the next single day, matching the exact
   specification: 60 days of history -> next day's price.
3. All error metrics are computed on inverse-transformed (original price
   scale) values, never on the raw [0, 1] scaled values, since MAE/RMSE
   in scaled-space are not interpretable in dollar terms.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

RANDOM_SEED = 42


def set_global_seeds(seed=RANDOM_SEED):
    """Fix seeds across numpy/tensorflow for reproducible training runs."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def scale_train_test(train_series, test_series):
    """
    Fit a MinMaxScaler exclusively on the training series, then transform
    both the training and test series using those fitted parameters.

    Parameters
    ----------
    train_series : pd.Series
        Chronologically-ordered training target values (e.g. Adj Close).
    test_series : pd.Series
        Chronologically-ordered test target values, occurring strictly
        after train_series.

    Returns
    -------
    scaler : sklearn.preprocessing.MinMaxScaler
        Fitted only on train_series; reused for all future inverse
        transforms.
    train_scaled : np.ndarray, shape (n_train, 1)
    test_scaled : np.ndarray, shape (n_test, 1)
    """
    train_values = train_series.values.reshape(-1, 1).astype("float64")
    test_values = test_series.values.reshape(-1, 1).astype("float64")

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_values)
    test_scaled = scaler.transform(test_values)  # transform only, never fit on test

    return scaler, train_scaled, test_scaled


def create_sequences(scaled_array, lookback=60):
    """
    Build sliding-window (X, y) supervised-learning pairs from a scaled
    1D-equivalent array: each X[i] is the previous `lookback` values, and
    y[i] is the single value immediately following that window.

    Parameters
    ----------
    scaled_array : np.ndarray, shape (n, 1)
        Scaled series (output of scale_train_test).
    lookback : int
        Number of prior trading days used to predict the next day.

    Returns
    -------
    X : np.ndarray, shape (n - lookback, lookback, 1)
    y : np.ndarray, shape (n - lookback,)
    """
    if len(scaled_array) <= lookback:
        raise ValueError(
            f"Series length ({len(scaled_array)}) must exceed lookback ({lookback}) "
            "to construct at least one training sequence."
        )

    X, y = [], []
    flat = scaled_array.flatten()
    for i in range(lookback, len(flat)):
        X.append(flat[i - lookback:i])
        y.append(flat[i])

    X = np.array(X).reshape(-1, lookback, 1)
    y = np.array(y)
    return X, y


def build_lstm_model(lookback=60, lstm_units=64, dropout_rate=0.2, learning_rate=1e-3):
    """
    Construct a Keras LSTM architecture:
        Input(lookback, 1)
        -> LSTM(lstm_units, return_sequences=True) -> Dropout
        -> LSTM(lstm_units // 2)                    -> Dropout
        -> Dense(1)  [linear output, single next-day price]

    The two-layer stacked LSTM with dropout between layers provides
    sufficient capacity to capture multi-scale temporal patterns in daily
    price/return data while the dropout regularization mitigates
    overfitting to the training window's specific noise.

    Parameters
    ----------
    lookback : int
        Must match the lookback used in create_sequences.
    lstm_units : int
        Number of units in the first LSTM layer (second layer uses half).
    dropout_rate : float
        Dropout probability applied after each LSTM layer.
    learning_rate : float
        Adam optimizer learning rate.

    Returns
    -------
    model : tf.keras.Model
        Compiled with Adam optimizer and mean-squared-error loss.
    """
    model = Sequential([
        Input(shape=(lookback, 1)),
        LSTM(lstm_units, return_sequences=True),
        Dropout(dropout_rate),
        LSTM(max(1, lstm_units // 2), return_sequences=False),
        Dropout(dropout_rate),
        Dense(1, activation="linear"),
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss="mean_squared_error")
    return model


def train_lstm_model(model, X_train, y_train, epochs=50, batch_size=32,
                      validation_split=0.1, patience=10, verbose=0):
    """
    Train the LSTM with early stopping on validation loss to prevent
    overfitting beyond the point of diminishing returns.

    Parameters
    ----------
    model : tf.keras.Model
    X_train : np.ndarray, shape (n, lookback, 1)
    y_train : np.ndarray, shape (n,)
    epochs : int
    batch_size : int
    validation_split : float
        Fraction of X_train/y_train held out (chronologically, since Keras
        takes the trailing fraction by default without shuffling before the
        split when shuffle=False is not explicitly set for validation_split
        — we therefore also pass shuffle=False to preserve temporal order
        within the training data itself).
    patience : int
        Number of epochs with no validation-loss improvement before stopping.
    verbose : int

    Returns
    -------
    history : tf.keras.callbacks.History
    """
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        shuffle=False,
        callbacks=[early_stop],
        verbose=verbose,
    )
    return history


def generate_test_forecasts(model, scaler, train_series, test_series, lookback=60):
    """
    Produce one-step-ahead forecasts for every day in the test window using
    a rolling window of the most recent `lookback` ACTUAL (not predicted)
    values. This is the standard approach for benchmarking next-day
    forecast accuracy over a historical test period: each prediction uses
    real observed history up to that point, so errors do not compound
    across the window (compounding recursive forecasts are reserved for
    genuine future forecasting beyond the available data — see Task 3).

    Parameters
    ----------
    model : tf.keras.Model
        Trained LSTM model.
    scaler : sklearn.preprocessing.MinMaxScaler
        The scaler fit on train_series (from scale_train_test).
    train_series : pd.Series
        Chronologically-ordered training target values.
    test_series : pd.Series
        Chronologically-ordered test target values, immediately following
        train_series with no gap or overlap.
    lookback : int
        Must match the lookback used during training.

    Returns
    -------
    forecast_series : pd.Series
        Index-aligned with test_series, values in original price scale.
    """
    if train_series.index.max() >= test_series.index.min():
        raise ValueError(
            "Temporal leakage detected: train_series must end strictly before "
            "test_series begins."
        )

    combined_values = pd.concat([train_series, test_series]).values.reshape(-1, 1).astype("float64")
    combined_scaled = scaler.transform(combined_values).flatten()

    n_train = len(train_series)
    n_test = len(test_series)

    predictions_scaled = []
    for i in range(n_test):
        window_end = n_train + i
        window_start = window_end - lookback
        if window_start < 0:
            raise ValueError(
                f"Not enough history to form a {lookback}-day window at test "
                f"index {i}. Training set must have at least {lookback} rows."
            )
        window = combined_scaled[window_start:window_end].reshape(1, lookback, 1)
        pred_scaled = model.predict(window, verbose=0)[0, 0]
        predictions_scaled.append(pred_scaled)

    predictions_scaled = np.array(predictions_scaled).reshape(-1, 1)
    predictions_original = scaler.inverse_transform(predictions_scaled).flatten()

    return pd.Series(predictions_original, index=test_series.index, name="LSTM_Forecast")


def run_lstm_pipeline(train_series, test_series, lookback=60, lstm_units=64,
                       dropout_rate=0.2, learning_rate=1e-3, epochs=50,
                       batch_size=32, validation_split=0.1, patience=10,
                       seed=RANDOM_SEED, verbose=0):
    """
    End-to-end LSTM pipeline: seed -> scale (train-only fit) -> window ->
    build -> train (early stopping) -> one-step-ahead test forecasting ->
    inverse transform to original price scale.

    Parameters
    ----------
    train_series, test_series : pd.Series
        Chronologically-ordered, non-overlapping target series.
    lookback : int
    lstm_units : int
    dropout_rate : float
    learning_rate : float
    epochs : int
    batch_size : int
    validation_split : float
    patience : int
    seed : int
    verbose : int

    Returns
    -------
    dict with keys:
        "model"     : trained tf.keras.Model
        "scaler"    : fitted MinMaxScaler
        "history"   : tf.keras.callbacks.History
        "forecast"  : pd.Series, indexed identically to test_series,
                      in original price scale
    """
    set_global_seeds(seed)

    scaler, train_scaled, _ = scale_train_test(train_series, test_series)
    X_train, y_train = create_sequences(train_scaled, lookback=lookback)

    model = build_lstm_model(
        lookback=lookback,
        lstm_units=lstm_units,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
    )
    history = train_lstm_model(
        model, X_train, y_train,
        epochs=epochs, batch_size=batch_size,
        validation_split=validation_split, patience=patience, verbose=verbose,
    )

    forecast_series = generate_test_forecasts(
        model, scaler, train_series, test_series, lookback=lookback
    )

    return {
        "model": model,
        "scaler": scaler,
        "history": history,
        "forecast": forecast_series,
    }
