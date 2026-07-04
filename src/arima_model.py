"""
arima_model.py
ARIMA/SARIMA modeling pipeline: automated (p, d, q) order search via
pmdarima.auto_arima, residual diagnostics (Ljung-Box test), and
out-of-sample forecasting with confidence intervals.
"""

import numpy as np
import pandas as pd
import pmdarima as pm
from statsmodels.stats.diagnostic import acorr_ljungbox


def find_optimal_order(train_series, seasonal=False, m=1,
                        max_p=5, max_d=2, max_q=5,
                        max_P=2, max_D=1, max_Q=2,
                        information_criterion="aic"):
    """
    Search for the optimal (p, d, q) [and seasonal (P, D, Q, m) if seasonal=True]
    order using pmdarima's stepwise auto_arima, which is far more efficient
    than a brute-force grid search over the same parameter space.

    Parameters
    ----------
    train_series : pd.Series
        Training target series, chronologically ordered (e.g. Adj Close or
        daily returns). No NaNs permitted.
    seasonal : bool
        Whether to search seasonal (P, D, Q, m) terms in addition to (p, d, q).
    m : int
        Seasonal periodicity (e.g. 252 for annual seasonality on daily trading
        data — use with caution given the computational cost; 5 for a weekly
        trading-day cycle is far more tractable). Ignored if seasonal=False.
    max_p, max_d, max_q : int
        Upper bounds for the non-seasonal search space.
    max_P, max_D, max_Q : int
        Upper bounds for the seasonal search space (used only if seasonal=True).
    information_criterion : str
        Criterion used to select the best model ("aic", "bic", "hqic", "oob").

    Returns
    -------
    fitted_model : pmdarima.arima.ARIMA
        The best-fit auto_arima model object, already fit on train_series.
    order_summary : dict
        Human-readable summary of the selected (p, d, q) / seasonal orders
        and the corresponding information criterion value.
    """
    train_series = train_series.dropna()
    if train_series.isna().any():
        raise ValueError("train_series contains NaNs after dropna(); check upstream cleaning.")

    fitted_model = pm.auto_arima(
        train_series,
        start_p=0, start_q=0,
        max_p=max_p, max_d=max_d, max_q=max_q,
        seasonal=seasonal,
        m=m if seasonal else 1,
        start_P=0, start_Q=0,
        max_P=max_P, max_D=max_D, max_Q=max_Q,
        information_criterion=information_criterion,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        trace=False,
    )

    order_summary = {
        "order": fitted_model.order,
        "seasonal_order": fitted_model.seasonal_order if seasonal else None,
        "aic": fitted_model.aic(),
        "bic": fitted_model.bic(),
    }
    return fitted_model, order_summary


def ljung_box_diagnostics(fitted_model, lags=None, alpha=0.05):
    """
    Run the Ljung-Box test on model residuals to check for remaining
    autocorrelation. A well-specified ARIMA/SARIMA model should leave
    residuals that behave like white noise (i.e. p-values > alpha at all
    tested lags, meaning we fail to reject the null hypothesis of "no
    autocorrelation").

    Parameters
    ----------
    fitted_model : pmdarima.arima.ARIMA
        A fitted auto_arima model.
    lags : list[int] or None
        Specific lags to test. Defaults to [5, 10, 15, 20] if None, capped
        below the number of residual observations.
    alpha : float
        Significance threshold.

    Returns
    -------
    pd.DataFrame
        Indexed by lag, with columns lb_stat, lb_pvalue, and a boolean
        "white_noise_residuals" verdict (True = no significant
        autocorrelation detected at that lag).
    """
    residuals = fitted_model.resid()
    residuals = pd.Series(residuals).dropna()

    if lags is None:
        candidate_lags = [5, 10, 15, 20]
        lags = [lag for lag in candidate_lags if lag < len(residuals)]
        if not lags:
            lags = [max(1, len(residuals) // 2)]

    lb_result = acorr_ljungbox(residuals, lags=lags, return_df=True)
    lb_result = lb_result.rename(columns={"lb_stat": "lb_stat", "lb_pvalue": "lb_pvalue"})
    lb_result["white_noise_residuals"] = lb_result["lb_pvalue"] > alpha
    lb_result.index.name = "lag"
    return lb_result


def forecast_arima(fitted_model, n_periods, alpha=0.05):
    """
    Generate out-of-sample forecasts with confidence intervals.

    Parameters
    ----------
    fitted_model : pmdarima.arima.ARIMA
    n_periods : int
        Number of steps ahead to forecast (should equal len(test_series)
        for like-for-like evaluation against a held-out test window).
    alpha : float
        Significance level for the confidence interval (0.05 -> 95% CI).

    Returns
    -------
    forecast : np.ndarray, shape (n_periods,)
    conf_int : np.ndarray, shape (n_periods, 2)
        Columns are [lower_bound, upper_bound].
    """
    forecast, conf_int = fitted_model.predict(n_periods=n_periods, return_conf_int=True, alpha=alpha)
    return np.asarray(forecast), np.asarray(conf_int)


def run_arima_pipeline(train_series, test_series, seasonal=False, m=1,
                        max_p=5, max_d=2, max_q=5, alpha=0.05):
    """
    End-to-end ARIMA/SARIMA pipeline: order search -> fit -> residual
    diagnostics -> out-of-sample forecast aligned to test_series' index.

    Parameters
    ----------
    train_series : pd.Series
        Chronologically-ordered training target (DatetimeIndex).
    test_series : pd.Series
        Chronologically-ordered held-out evaluation target (DatetimeIndex),
        occurring strictly after train_series in time.
    seasonal : bool
    m : int
    max_p, max_d, max_q : int
    alpha : float

    Returns
    -------
    dict with keys:
        "model"           : fitted pmdarima.arima.ARIMA
        "order_summary"   : dict of selected orders and information criteria
        "ljung_box"       : pd.DataFrame of residual diagnostics
        "forecast"        : pd.Series, indexed identically to test_series
        "conf_int_lower"  : pd.Series
        "conf_int_upper"  : pd.Series
    """
    if train_series.index.max() >= test_series.index.min():
        raise ValueError(
            "Temporal leakage detected: train_series must end strictly before "
            "test_series begins."
        )

    fitted_model, order_summary = find_optimal_order(
        train_series, seasonal=seasonal, m=m, max_p=max_p, max_d=max_d, max_q=max_q
    )

    ljung_box_results = ljung_box_diagnostics(fitted_model, alpha=alpha)

    n_periods = len(test_series)
    forecast_values, conf_int = forecast_arima(fitted_model, n_periods=n_periods, alpha=alpha)

    forecast_series = pd.Series(forecast_values, index=test_series.index, name="ARIMA_Forecast")
    conf_int_lower = pd.Series(conf_int[:, 0], index=test_series.index, name="Lower_CI")
    conf_int_upper = pd.Series(conf_int[:, 1], index=test_series.index, name="Upper_CI")

    return {
        "model": fitted_model,
        "order_summary": order_summary,
        "ljung_box": ljung_box_results,
        "forecast": forecast_series,
        "conf_int_lower": conf_int_lower,
        "conf_int_upper": conf_int_upper,
    }
