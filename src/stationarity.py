"""
stationarity.py
Augmented Dickey-Fuller stationarity testing.
"""

import pandas as pd
from statsmodels.tsa.stattools import adfuller


def adf_test(series, name, alpha=0.05):
    """
    Run the Augmented Dickey-Fuller test on a series.

    H0: series has a unit root (non-stationary)
    H1: series is stationary

    Returns a dict summarizing the statistic, p-value, critical values,
    and a boolean stationarity verdict at the given alpha.
    """
    series = series.dropna()
    result = adfuller(series, autolag="AIC")
    return {
        "Series": name,
        "ADF Statistic": result[0],
        "p-value": result[1],
        "# Lags Used": result[2],
        "# Observations": result[3],
        "Critical Value (1%)": result[4]["1%"],
        "Critical Value (5%)": result[4]["5%"],
        "Critical Value (10%)": result[4]["10%"],
        "Stationary (p<alpha)": bool(result[1] < alpha),
    }


def run_adf_battery(clean_data, price_col="Adj Close", return_col="Daily_Return", alpha=0.05):
    """Run ADF tests on both price and return series for every ticker."""
    results = []
    for ticker, df in clean_data.items():
        results.append(adf_test(df[price_col], f"{ticker} - {price_col}", alpha))
        results.append(adf_test(df[return_col], f"{ticker} - {return_col}", alpha))
    return pd.DataFrame(results).set_index("Series")
