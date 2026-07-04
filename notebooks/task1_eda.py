# %% [markdown]
# # Task 1 — Preprocess and Explore the Data
# GMF Investments | TSLA, BND, SPY | 2015-01-01 to 2026-06-30
#
# This notebook is a thin orchestration layer: all logic lives in `src/`
# as tested, reusable modules. Run `pytest tests/` from the project root
# to verify the modules independently of this notebook.

# %%
import sys
import os
import warnings

warnings.filterwarnings("ignore")

# Allow imports from src/ when running from notebooks/
sys.path.append(os.path.abspath(".."))

import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import fetch_data
from src.data_cleaning import clean_and_prepare
from src.eda import summary_stats, detect_outliers, plot_closing_prices, plot_daily_returns, plot_rolling_volatility
from src.stationarity import run_adf_battery
from src.risk_metrics import compute_risk_table

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

TICKERS = ["TSLA", "BND", "SPY"]
START_DATE = "2015-01-01"
END_DATE = "2026-06-30"
PROCESSED_DATA_PATH = "../data/processed/"
RISK_FREE_RATE_ANNUAL = 0.02

# %% [markdown]
# ## 1. Fetch Historical Data

# %%
raw_data = fetch_data(TICKERS, START_DATE, END_DATE)
for ticker, df in raw_data.items():
    print(f"{ticker}: {len(df)} rows, {df.index.min().date()} to {df.index.max().date()}")

# %% [markdown]
# ## 2. Clean, Reindex, and Compute Returns

# %%
clean_data = clean_and_prepare(raw_data)
for ticker, df in clean_data.items():
    print(f"{ticker}: {len(df)} rows after cleaning, remaining NaNs = {df.isna().sum().sum()}")

# %% [markdown]
# ## 3. Summary Statistics & Volatility Analysis

# %%
summary_df = summary_stats(clean_data)
print(summary_df.round(4))

# %%
plot_closing_prices(clean_data, save_path=f"{PROCESSED_DATA_PATH}closing_prices.png")
plt.show()

# %%
plot_daily_returns(clean_data, save_path=f"{PROCESSED_DATA_PATH}daily_returns.png")
plt.show()

# %%
plot_rolling_volatility(clean_data, window=30, save_path=f"{PROCESSED_DATA_PATH}rolling_volatility.png")
plt.show()

# %%
for ticker, df in clean_data.items():
    outliers = detect_outliers(df, ticker)
    print(f"\n{ticker}: {len(outliers)} outlier days (|z| > 3)")
    if not outliers.empty:
        print(outliers.sort_values("Daily_Return"))

# %% [markdown]
# ## 4. Stationarity Testing (Augmented Dickey-Fuller)
#
# **H0:** the series has a unit root (non-stationary)
# **H1:** the series is stationary
# Decision rule: **p-value < 0.05** → reject H0 → series is stationary.

# %%
adf_df = run_adf_battery(clean_data)
print(adf_df.round(4))

# %% [markdown]
# **Interpretation:**
# - Closing price series are typically **non-stationary** (p > 0.05) — prices
#   drift with trends/random-walk behavior, confirming the need for
#   differencing (the `d` parameter in ARIMA).
# - Daily return series are typically **stationary** (p < 0.05) — returns
#   fluctuate around a constant mean with roughly constant variance, which is
#   why ARIMA is usually applied to returns (or with `d=1` on prices).

# %% [markdown]
# ## 5. Risk Metrics — VaR (95%) and Historical Sharpe Ratio

# %%
risk_df = compute_risk_table(clean_data, risk_free_rate_annual=RISK_FREE_RATE_ANNUAL)
print(risk_df.round(4))

# %% [markdown]
# ## 6. Save Processed Data

# %%
for ticker, df in clean_data.items():
    df.to_csv(f"{PROCESSED_DATA_PATH}{ticker}_processed.csv")

summary_df.to_csv(f"{PROCESSED_DATA_PATH}summary_statistics.csv")
adf_df.to_csv(f"{PROCESSED_DATA_PATH}adf_test_results.csv")
risk_df.to_csv(f"{PROCESSED_DATA_PATH}risk_metrics.csv")

print("Task 1 complete. Processed files saved to:", PROCESSED_DATA_PATH)
