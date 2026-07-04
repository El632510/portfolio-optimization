import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import clean_series, add_returns, clean_and_prepare


def make_gappy_df():
    """Business-day index with a couple of missing dates and one NaN value."""
    dates = pd.bdate_range("2023-01-02", "2023-01-13")
    # simulate a data gap by dropping a couple of rows
    dates = dates.delete([2, 5])
    df = pd.DataFrame(
        {
            "Open": np.linspace(100, 110, len(dates)),
            "High": np.linspace(101, 111, len(dates)),
            "Low": np.linspace(99, 109, len(dates)),
            "Close": np.linspace(100, 110, len(dates)),
            "Adj Close": np.linspace(100, 110, len(dates)),
            "Volume": np.linspace(1000, 2000, len(dates)),
        },
        index=dates,
    )
    df.loc[df.index[3], "Adj Close"] = np.nan
    return df


def test_clean_series_fills_business_day_gaps():
    df = make_gappy_df()
    cleaned = clean_series(df)

    full_range = pd.bdate_range(df.index.min(), df.index.max())
    assert len(cleaned) == len(full_range)
    assert cleaned.index.is_monotonic_increasing


def test_clean_series_no_missing_values():
    df = make_gappy_df()
    cleaned = clean_series(df)
    assert cleaned.isna().sum().sum() == 0


def test_clean_series_volume_is_integer():
    df = make_gappy_df()
    cleaned = clean_series(df)
    assert pd.api.types.is_integer_dtype(cleaned["Volume"])


def test_add_returns_drops_first_row_and_adds_columns():
    df = make_gappy_df()
    cleaned = clean_series(df)
    with_returns = add_returns(cleaned)

    assert "Daily_Return" in with_returns.columns
    assert "Log_Return" in with_returns.columns
    assert len(with_returns) == len(cleaned) - 1
    assert with_returns["Daily_Return"].isna().sum() == 0


def test_clean_and_prepare_multiple_tickers():
    data = {"AAA": make_gappy_df(), "BBB": make_gappy_df()}
    prepared = clean_and_prepare(data)

    assert set(prepared.keys()) == {"AAA", "BBB"}
    for df in prepared.values():
        assert "Daily_Return" in df.columns
        assert df.isna().sum().sum() == 0
