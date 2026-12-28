"""Share prices for the app: live from SimFin, with saved prices as a fallback."""

import logging
from datetime import date
from pathlib import Path

import polars as pl

from src.pysimfin import PySimFin

BUNDLED_PRICES = Path(__file__).parent.parent / "data" / "app_prices.parquet"

# The order the models were trained on (see src/etl.py). Models receive a plain
# array, so the order matters.
FEATURE_COLUMNS = [
    "Open", "High", "Low", "Close", "Volume", "Dividend", "Shares Outstanding",
    "daily_return", "ma_5", "ma_20", "volatility_20",
    "return_lag_1", "return_lag_2", "return_lag_3",
]

# Bulk download column -> SimFin API column
API_COLUMNS = {
    "Open": "Opening Price",
    "High": "Highest Price",
    "Low": "Lowest Price",
    "Close": "Last Closing Price",
    "Adj. Close": "Adjusted Closing Price",
    "Volume": "Trading Volume",
    "Dividend": "Dividend Paid",
    "Shares Outstanding": "Common Shares Outstanding",
}


def load_bundled_prices(ticker: str) -> pl.DataFrame:
    """Saved prices (to March 2025) with the same column names as the API."""
    return (
        pl.read_parquet(BUNDLED_PRICES)
        .filter(pl.col("Ticker") == ticker)
        .drop("Ticker")
        .rename(API_COLUMNS)
        .sort("Date")
    )


def get_prices(ticker: str, start: str, end: str) -> tuple[pl.DataFrame, bool]:
    """Return (prices, is_live).

    Falls back to saved prices if there is no API key or SimFin fails. When the
    requested dates are not covered, the latest saved window of the same length is used.
    """
    try:
        prices = PySimFin().get_share_prices(ticker, start, end)
        if not prices.is_empty():
            return prices, True
    except Exception as exc:
        logging.warning("SimFin unavailable, using saved prices: %s", exc)

    saved = load_bundled_prices(ticker)
    window = saved.filter(pl.col("Date").is_between(pl.lit(start), pl.lit(end)))
    if window.is_empty():
        days = (date.fromisoformat(end) - date.fromisoformat(start)).days
        first = date.fromisoformat(saved["Date"].max()).toordinal() - days
        window = saved.filter(pl.col("Date") >= date.fromordinal(max(first, 1)).isoformat())
    return window, False
