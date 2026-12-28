"""Open every page and press its button, without an API key or network."""

from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from src.prices import FEATURE_COLUMNS

ROOT = Path(__file__).parent.parent
TICKERS = ["MSFT", "GOOG", "AMZN", "TSLA", "NVDA"]


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.setenv("SIMFIN_API_KEY", "")


def run(page):
    return AppTest.from_file(str(ROOT / page), default_timeout=60).run()


def assert_ok(app):
    assert not app.exception, app.exception[0].value
    assert not app.error, app.error[0].value


def test_home_loads():
    assert_ok(run("Home.py"))


@pytest.mark.parametrize("page", ["pages/2_Go_Live.py", "pages/3_Backtesting.py"])
@pytest.mark.parametrize("ticker", TICKERS)
def test_page_runs_for_ticker(page, ticker):
    app = run(page)
    app.selectbox[0].select(ticker)
    app.button[0].click().run()
    assert_ok(app)
    assert app.dataframe, "no results were shown"


def test_feature_order_matches_training_data():
    trained_on = pl.read_parquet(ROOT / "data/tickers_ml_ready/msft_ml_ready.parquet").columns
    assert FEATURE_COLUMNS == [c for c in trained_on if c not in ("Date", "target")]
