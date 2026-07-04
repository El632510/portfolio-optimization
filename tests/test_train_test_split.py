import numpy as np
import pandas as pd
import pytest

from src.train_test_split import chronological_split, validate_no_leakage


def make_price_df():
    dates = pd.bdate_range("2015-01-01", "2026-06-30")
    prices = 100 + np.cumsum(np.random.default_rng(0).normal(0, 1, len(dates)))
    return pd.DataFrame({"Adj Close": prices}, index=dates)


def test_chronological_split_basic_boundaries():
    df = make_price_df()
    train_df, test_df = chronological_split(
        df, "2015-01-01", "2024-12-31", "2025-01-01", "2026-06-30"
    )
    assert train_df.index.max() < test_df.index.min()
    assert train_df.index.max().year == 2024
    assert test_df.index.min().year == 2025


def test_chronological_split_no_overlap_raises():
    df = make_price_df()
    with pytest.raises(ValueError, match="strictly before"):
        chronological_split(df, "2015-01-01", "2025-01-05", "2025-01-01", "2026-06-30")


def test_chronological_split_empty_train_raises():
    df = make_price_df()
    with pytest.raises(ValueError, match="empty"):
        chronological_split(df, "2010-01-01", "2010-06-01", "2025-01-01", "2026-06-30")


def test_chronological_split_empty_test_raises():
    df = make_price_df()
    with pytest.raises(ValueError, match="empty"):
        chronological_split(df, "2015-01-01", "2024-12-31", "2030-01-01", "2031-01-01")


def test_chronological_split_non_datetime_index_raises():
    df = pd.DataFrame({"Adj Close": [1, 2, 3]})  # default RangeIndex
    with pytest.raises(ValueError, match="DatetimeIndex"):
        chronological_split(df, "2015-01-01", "2024-12-31", "2025-01-01", "2026-06-30")


def test_validate_no_leakage_passes_for_correct_split():
    df = make_price_df()
    train_df, test_df = chronological_split(
        df, "2015-01-01", "2024-12-31", "2025-01-01", "2026-06-30"
    )
    assert validate_no_leakage(train_df, test_df) is True


def test_validate_no_leakage_fails_for_overlapping_data():
    df = make_price_df()
    train_df = df.loc["2015-01-01":"2025-06-30"]
    test_df = df.loc["2025-01-01":"2026-06-30"]  # overlaps with train
    with pytest.raises(AssertionError):
        validate_no_leakage(train_df, test_df)
