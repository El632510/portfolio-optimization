# GMF Investments — Portfolio Optimization (KAIM Week 9)

Time series forecasting for portfolio management across TSLA, BND, and SPY
(2015-01-01 to 2026-06-30).

## Project Structure

```
portfolio-optimization/
├── .github/workflows/unittests.yml   # CI: runs pytest on every push/PR
├── .vscode/settings.json
├── data/
│   ├── raw/                          # untracked raw pulls (gitignored)
│   └── processed/                    # cleaned CSVs, plots, metrics tables
├── notebooks/
│   └── task1_eda.ipynb               # thin orchestration — calls src/
├── src/                              # all reusable, tested logic
│   ├── data_loader.py                # yfinance fetch
│   ├── data_cleaning.py              # reindex, interpolate, returns
│   ├── eda.py                        # summary stats, outliers, plots
│   ├── stationarity.py               # ADF testing
│   └── risk_metrics.py               # VaR, Sharpe Ratio
├── tests/                            # pytest unit tests, one file per module
├── scripts/
├── requirements-task1.txt            # fast install, no TensorFlow
├── requirements.txt                  # full deps (adds TensorFlow, pmdarima, PyPortfolioOpt)
└── pytest.ini
```

**Why modular?** Each `src/` module does one job and is independently
tested in `tests/`. Notebooks stay thin — they import functions from
`src/` and orchestrate/visualize, rather than containing business logic.
This mirrors production practice and makes Task 2+ reuse Task 1's
cleaning/risk functions with zero duplication.

## Setup (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-task1.txt
```

Install the full set (TensorFlow, pmdarima, PyPortfolioOpt) only when you
reach Task 2:

```bat
pip install -r requirements.txt
```

## Running Tests Locally

From the project root:

```bat
pytest tests/ -v
```

All tests use synthetic data — no network calls — so they run the same
locally and in CI.

## Git Workflow (per task, as required by KAIM)

Use one branch per task, commit in small logical steps, and open a PR into
`main` when the task is complete. CI (`.github/workflows/unittests.yml`)
runs `pytest` automatically on every push and PR.

```bat
REM Task 1
git checkout -b task-1-eda
git add src/data_loader.py src/data_cleaning.py tests/test_data_cleaning.py
git commit -m "Task 1: add data loader and cleaning module + tests"
git add src/eda.py tests/test_eda.py
git commit -m "Task 1: add EDA module (summary stats, outliers, plots) + tests"
git add src/stationarity.py tests/test_stationarity.py
git commit -m "Task 1: add ADF stationarity testing module + tests"
git add src/risk_metrics.py tests/test_risk_metrics.py
git commit -m "Task 1: add VaR and Sharpe Ratio risk metrics module + tests"
git add notebooks/task1_eda.ipynb
git commit -m "Task 1: add orchestration notebook"
git push origin task-1-eda
REM open a PR: task-1-eda -> main, confirm CI passes, then merge

REM Task 2 (later)
git checkout main
git pull
git checkout -b task-2-forecasting-models
REM ... commit ARIMA/SARIMA module, LSTM module, and their tests similarly
git push origin task-2-forecasting-models
```

Repeat this branch → commit-by-module → push → PR → CI-pass → merge cycle
for Tasks 2 through 5, keeping `main` always green.

## CI/CD

`.github/workflows/unittests.yml` triggers on push to `main`/`task-*`
branches and on pull requests into `main`. It installs
`requirements-task1.txt` (kept TensorFlow-free so CI stays fast) and runs
the full `pytest` suite across Python 3.10 and 3.11. A non-blocking
`flake8` step also reports style issues without failing the build.
