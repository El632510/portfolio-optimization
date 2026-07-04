"""
train_test_split.py
Chronological (time-ordered) train/test partitioning for financial time series.

CRITICAL: Financial time series must never be split with random shuffling.
Doing so leaks future information into the training set (the model would
"see" post-split volatility regimes during training) and produces
artificially optimistic backtest results that will not hold up in
production. All splitting here is a strict date-based partition.
"""

import pandas as pd


def chronological_split(df, train_start, train_end, test_start, test_end):
    """
    Partition a time-indexed DataFrame into chronological train/test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Must have a DatetimeIndex, sorted ascending.
    train_start, train_end, test_start, test_end : str ("YYYY-MM-DD")
        Inclusive boundary dates for each partition.

    Returns
    -------
    (train_df, test_df) : tuple[pd.DataFrame, pd.DataFrame]

    Raises
    ------
    ValueError
        If the index is not a DatetimeIndex, if train/test windows overlap,
        or if either resulting partition is empty.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex for chronological splitting.")

    train_start_ts = pd.Timestamp(train_start)
    train_end_ts = pd.Timestamp(train_end)
    test_start_ts = pd.Timestamp(test_start)
    test_end_ts = pd.Timestamp(test_end)

    if train_end_ts >= test_start_ts:
        raise ValueError(
            f"train_end ({train_end}) must be strictly before test_start ({test_start}) "
            "to prevent train/test overlap and temporal leakage."
        )

    df_sorted = df.sort_index()

    train_df = df_sorted.loc[train_start_ts:train_end_ts].copy()
    test_df = df_sorted.loc[test_start_ts:test_end_ts].copy()

    if train_df.empty:
        raise ValueError(
            f"Training partition is empty for range {train_start} to {train_end}. "
            "Check that the DataFrame's date range covers this window."
        )
    if test_df.empty:
        raise ValueError(
            f"Test partition is empty for range {test_start} to {test_end}. "
            "Check that the DataFrame's date range covers this window."
        )

    # Hard guard against leakage: no row in test_df should precede the last
    # row of train_df.
    if test_df.index.min() <= train_df.index.max():
        raise ValueError(
            "Temporal leakage detected: earliest test date "
            f"({test_df.index.min().date()}) is not strictly after the latest "
            f"training date ({train_df.index.max().date()})."
        )

    return train_df, test_df


def validate_no_leakage(train_df, test_df):
    """
    Explicit assertion helper: raises AssertionError if any temporal overlap
    or ordering violation exists between train_df and test_df. Intended to be
    called right before model fitting as a final safety check.
    """
    assert isinstance(train_df.index, pd.DatetimeIndex), "train_df must have a DatetimeIndex."
    assert isinstance(test_df.index, pd.DatetimeIndex), "test_df must have a DatetimeIndex."
    assert train_df.index.max() < test_df.index.min(), (
        f"Leakage: train ends {train_df.index.max().date()}, "
        f"test begins {test_df.index.min().date()}."
    )
    assert train_df.index.is_monotonic_increasing, "train_df index must be chronologically sorted."
    assert test_df.index.is_monotonic_increasing, "test_df index must be chronologically sorted."
    return True
