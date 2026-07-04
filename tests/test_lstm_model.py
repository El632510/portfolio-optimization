import numpy as np
import pandas as pd
import pytest

from src.lstm_model import (
    scale_train_test,
    create_sequences,
    build_lstm_model,
    train_lstm_model,
    generate_test_forecasts,
    run_lstm_pipeline,
    set_global_seeds,
)


def make_price_series(n=200, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-01", periods=n)
    prices = 100 + np.cumsum(rng.normal(0, 1, n))
    return pd.Series(prices, index=dates, name="Adj Close")


def test_scale_train_test_fits_only_on_train():
    full_series = make_price_series(200)
    train_series = full_series.iloc[:150]
    test_series = full_series.iloc[150:]

    scaler, train_scaled, test_scaled = scale_train_test(train_series, test_series)

    assert train_scaled.min() >= 0.0 - 1e-9
    assert train_scaled.max() <= 1.0 + 1e-9
    # test_scaled is NOT guaranteed to be within [0, 1] since scaler
    # was fit only on train — this is expected and correct behavior.
    assert scaler.data_min_[0] == pytest.approx(train_series.min())
    assert scaler.data_max_[0] == pytest.approx(train_series.max())


def test_create_sequences_shapes():
    data = np.arange(100).reshape(-1, 1).astype("float64")
    X, y = create_sequences(data, lookback=10)
    assert X.shape == (90, 10, 1)
    assert y.shape == (90,)
    # First window should be [0..9], predicting 10
    np.testing.assert_array_equal(X[0].flatten(), np.arange(10))
    assert y[0] == 10


def test_create_sequences_raises_when_too_short():
    data = np.arange(5).reshape(-1, 1).astype("float64")
    with pytest.raises(ValueError, match="must exceed lookback"):
        create_sequences(data, lookback=10)


def test_build_lstm_model_output_shape():
    set_global_seeds(1)
    model = build_lstm_model(lookback=10, lstm_units=8, dropout_rate=0.1)
    dummy_input = np.zeros((4, 10, 1))
    output = model.predict(dummy_input, verbose=0)
    assert output.shape == (4, 1)


def test_train_lstm_model_reduces_loss():
    set_global_seeds(1)
    data = np.linspace(0, 1, 200).reshape(-1, 1)
    X, y = create_sequences(data, lookback=10)

    model = build_lstm_model(lookback=10, lstm_units=8, dropout_rate=0.0, learning_rate=0.01)
    history = train_lstm_model(
        model, X, y, epochs=15, batch_size=16, validation_split=0.1, patience=15, verbose=0
    )
    losses = history.history["loss"]
    assert losses[-1] < losses[0]


def test_generate_test_forecasts_correct_length_and_index():
    set_global_seeds(1)
    full_series = make_price_series(150)
    train_series = full_series.iloc[:120]
    test_series = full_series.iloc[120:]
    lookback = 10

    scaler, train_scaled, _ = scale_train_test(train_series, test_series)
    X_train, y_train = create_sequences(train_scaled, lookback=lookback)
    model = build_lstm_model(lookback=lookback, lstm_units=8, dropout_rate=0.0)
    train_lstm_model(model, X_train, y_train, epochs=2, batch_size=16, verbose=0)

    forecast = generate_test_forecasts(model, scaler, train_series, test_series, lookback=lookback)
    assert len(forecast) == len(test_series)
    assert forecast.index.equals(test_series.index)
    assert forecast.notna().all()


def test_generate_test_forecasts_raises_on_leakage():
    set_global_seeds(1)
    full_series = make_price_series(150)
    train_series = full_series.iloc[:120]
    test_series = full_series.iloc[110:]  # overlaps with train

    scaler, train_scaled, _ = scale_train_test(train_series, full_series.iloc[120:])
    model = build_lstm_model(lookback=10, lstm_units=8)

    with pytest.raises(ValueError, match="leakage"):
        generate_test_forecasts(model, scaler, train_series, test_series, lookback=10)


def test_run_lstm_pipeline_end_to_end_small():
    full_series = make_price_series(150)
    train_series = full_series.iloc[:120]
    test_series = full_series.iloc[120:]

    result = run_lstm_pipeline(
        train_series, test_series,
        lookback=10, lstm_units=8, dropout_rate=0.0,
        epochs=3, batch_size=16, patience=3, verbose=0,
    )
    assert result["forecast"].index.equals(test_series.index)
    assert result["forecast"].notna().all()
