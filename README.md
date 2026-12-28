# Automated Daily Trading System

An ML-powered stock prediction system that fetches real-time data from SimFin and generates next-day price movement predictions.

![The app overview: model strategy compared with buy and hold for five stocks](docs/app-screenshot.png)

## Overview

This project implements a full end-to-end pipeline:

1. **ETL Pipeline**: Downloads bulk stock data from SimFin, cleans it, engineers features (moving averages, volatility, lag returns), normalizes, and outputs ML-ready datasets using Polars
2. **Model Training**: Compares Logistic Regression and Random Forest classifiers, keeps the best model for each ticker
3. **Web Application**: Streamlit app with live predictions via the SimFin API and historical backtesting
4. **Trading Strategy**: Buy-and-Sell strategy based on model predictions, compared against a Buy-and-Hold baseline

## Live Application

**[daily-trading-system.streamlit.app](https://daily-trading-system.streamlit.app)**

## Supported Tickers

MSFT, GOOG, AMZN, TSLA, NVDA

## Project Structure

```
Home.py                  # Streamlit entry point (page setup and navigation)
pages/
  1_Overview.py          # Results for all five stocks
  2_Go_Live.py           # Live prediction page
  3_Backtesting.py       # Trading strategy backtest page
src/
  pysimfin.py            # SimFin API wrapper (PySimFin class)
  prices.py              # Live prices, with saved prices as a fallback
  backtest.py            # Buy-and-sell simulation used by the app
  charts.py              # Shared chart styling
  etl.py                 # Standalone ETL script
  train_model.py         # Model training script (LR + RF comparison)
notebooks/
  Part_1.1_EDA_ETL.ipynb         # Data exploration and ETL pipeline
  Part_1.2_ML_Model.ipynb        # Model training and evaluation
  Part_1.3_Trading_Strategy.ipynb # Trading strategy backtest
models/                  # Trained model files (.joblib)
data/
  tickers_ml_ready/      # ML-ready Parquet files per ticker
  us-shareprices-daily.csv  # Raw SimFin bulk download (5 years of daily prices)
  us-companies.csv          # Company metadata from SimFin
  app_prices.parquet        # Prices for the 5 supported tickers, used by the app
docs/
  Executive_Summary.pdf  # Final executive summary with screenshots
```

## Setup

1. Clone the repository
2. Create a conda environment: `conda create -n my-assignment python=3.12`
3. Install dependencies: `pip install -r requirements.txt`
4. Add your SimFin API key to a `.env` file: `SIMFIN_API_KEY=your_key_here`
5. Run the app: `streamlit run Home.py`

The API key is optional. Without it, Go Live uses saved prices (to March 2025) and says so on the page; Backtesting never needs it.

The 434 MB raw price file is skipped when cloning. To run the notebooks, download it with
`git lfs pull --include="data/us-shareprices-daily.csv" --exclude=""`.

Run the tests with `python -m pytest`.

## Tech Stack

- **Polars** for data processing (superior performance with large datasets and Parquet files)
- **scikit-learn** for ML models (Logistic Regression, Random Forest)
- **SimFin** for financial data (bulk downloads + REST API)
- **Streamlit** for the web application

## Extension: Market Data Quality Checks (individual work)

*Added by Aylin Yasgul after the group project, in `src/data_quality_checks.py`.*

Runs the checks a market data team runs before prices feed downstream models: duplicate rows, missing values,
missing trading days, inconsistent open/high/low/close, zero or negative volume, stale prices (3+ days unchanged),
and abnormal jumps (beyond 5x the ticker's rolling 60-day volatility, separated from share-count changes that point to a corporate action).
Writes `reports/data_quality_exceptions.csv` and a summary in `reports/data_quality_report.md`.

On the raw SimFin sample in `data/` (54,999 records, 54 tickers, April 2020 to March 2025) it flagged
**8,060 problem ticker-days**, mostly stale and zero-volume prices on thinly traded stocks:

| Check | Records flagged | Tickers affected |
|---|---:|---:|
| Stale price (3+ days unchanged) | 7,705 | 34 |
| Zero or negative volume | 2,996 | 17 |
| Inconsistent open/high/low/close (incl. zero prices) | 966 | 3 |
| Abnormal price jump | 249 | 50 |
| Price jump with share count change | 1 | 1 |

Run it with `python src/data_quality_checks.py`.

## Team

- Martin Sebastian Schneider Vaquero
- Francisco Javier Santiago Concha Bambach
- Aylin Yasgul
- Qiufeng Cai
- Bader Al Eisa
