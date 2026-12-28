"""Buy-and-sell simulation on the test period, compared with buy and hold."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import polars as pl

from src.prices import FEATURE_COLUMNS, load_bundled_prices

ROOT = Path(__file__).parent.parent
COMPANIES = {
    "MSFT": "Microsoft", "GOOG": "Alphabet", "AMZN": "Amazon", "TSLA": "Tesla", "NVDA": "NVIDIA",
}


@dataclass
class Backtest:
    history: pl.DataFrame  # one row per trading day
    strategy_return: float  # percent
    hold_return: float  # percent
    accuracy: float  # share of days the model called correctly, percent


def load_model(ticker: str):
    return joblib.load(ROOT / "models" / f"{ticker.lower()}_best_model.joblib")


def run_backtest(ticker: str, initial_cash: float = 10_000) -> Backtest:
    """Trade one share a day on the last 20% of the data, the period models never trained on."""
    data = pl.read_parquet(ROOT / "data" / "tickers_ml_ready" / f"{ticker.lower()}_ml_ready.parquet")
    test = data.slice(int(len(data) * 0.8))

    model = load_model(ticker)
    X_test = test.select(FEATURE_COLUMNS).to_numpy()
    days = (
        test.select("Date", "target")
        .with_columns(
            pl.Series("prediction", model.predict(X_test)).cast(pl.Int64),
            pl.Series("probability_up", model.predict_proba(X_test)[:, 1]),
        )
        .join(
            load_bundled_prices(ticker).select(
                pl.col("Date").str.to_date("%Y-%m-%d"),
                pl.col("Adjusted Closing Price").alias("price"),
            ),
            on="Date",
            how="inner",
            maintain_order="left",
        )
    )

    cash, shares = initial_cash, 0
    actions, cash_left, values = [], [], []
    for price, prediction in days.select("price", "prediction").iter_rows():
        if prediction == 1 and cash >= price:
            shares, cash = shares + 1, cash - price
            actions.append("Buy")
        elif prediction == 0 and shares > 0:
            shares, cash = shares - 1, cash + price
            actions.append("Sell")
        else:
            actions.append("Hold")
        cash_left.append(round(cash, 2))
        values.append(cash + shares * price)

    # Buy and hold: spend as much as possible on day one
    first_price = days["price"][0]
    held = int(initial_cash // first_price)
    hold_values = days["price"] * held + (initial_cash - held * first_price)

    history = days.with_columns(
        pl.Series("action", actions),
        pl.Series("cash", cash_left, dtype=pl.Float64),
        pl.Series("strategy", values, dtype=pl.Float64),
        hold_values.alias("hold"),
    )
    return Backtest(
        history=history,
        strategy_return=(values[-1] / initial_cash - 1) * 100,
        hold_return=(hold_values[-1] / initial_cash - 1) * 100,
        accuracy=(days["prediction"] == days["target"]).mean() * 100,
    )
