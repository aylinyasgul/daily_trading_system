from datetime import date, timedelta

import polars as pl
import streamlit as st

from src.backtest import COMPANIES, load_model, run_backtest
from src.charts import price_history
from src.prices import FEATURE_COLUMNS, get_prices


@st.cache_data(ttl=300, show_spinner="Getting the latest prices")
def fetch_prices(ticker: str, start: str, end: str) -> tuple[pl.DataFrame, bool]:
    """Fetch share prices, live if possible (cached for 5 minutes)."""
    return get_prices(ticker, start, end)


def apply_etl(df: pl.DataFrame) -> pl.DataFrame:
    """Apply the same ETL transformations used during training."""
    column_map = {
        "Adjusted Closing Price": "Close",
        "Opening Price": "Open",
        "Highest Price": "High",
        "Lowest Price": "Low",
        "Trading Volume": "Volume",
        "Dividend Paid": "Dividend",
        "Common Shares Outstanding": "Shares Outstanding",
    }
    df = df.rename(column_map).drop("Last Closing Price")

    df = df.with_columns([
        pl.col("Date").str.to_date("%Y-%m-%d"),
        pl.col("Open").cast(pl.Float64),
        pl.col("High").cast(pl.Float64),
        pl.col("Low").cast(pl.Float64),
        pl.col("Close").cast(pl.Float64),
        pl.col("Volume").cast(pl.Int64),
        pl.col("Shares Outstanding").cast(pl.Int64),
    ]).sort("Date")

    df = df.with_columns(pl.col("Dividend").fill_null(0.0))

    df = df.with_columns([
        (pl.col("Close").pct_change()).alias("daily_return"),
        pl.col("Close").rolling_mean(window_size=5).alias("ma_5"),
        pl.col("Close").rolling_mean(window_size=20).alias("ma_20"),
        pl.col("Close").pct_change().rolling_std(window_size=20).alias("volatility_20"),
        (pl.col("Close").pct_change()).shift(1).alias("return_lag_1"),
        (pl.col("Close").pct_change()).shift(2).alias("return_lag_2"),
        (pl.col("Close").pct_change()).shift(3).alias("return_lag_3"),
    ])

    df = df.drop_nulls()

    numeric_cols = [c for c in df.columns if df[c].dtype in [pl.Float64, pl.Int64]]
    df = df.with_columns([
        pl.when(pl.col(c).max() == pl.col(c).min())
        .then(0.0)
        .otherwise((pl.col(c) - pl.col(c).min()) / (pl.col(c).max() - pl.col(c).min()))
        .alias(c)
        for c in numeric_cols
    ])

    return df


st.title("Next-day prediction")

pick, start_col, end_col = st.columns([2, 1, 1])
ticker = pick.selectbox("Company", list(COMPANIES), index=list(COMPANIES).index("TSLA"),
                        format_func=lambda t: f"{COMPANIES[t]} ({t})")
start_date = start_col.date_input("Prices from", date.today() - timedelta(days=90))
end_date = end_col.date_input("to", date.today())
company = COMPANIES[ticker]

if start_date >= end_date:
    st.warning("The start date must be before the end date.")
    st.stop()

raw_prices, is_live = fetch_prices(ticker, str(start_date), str(end_date))
transformed = apply_etl(raw_prices)

if transformed.is_empty():
    st.warning("The model needs at least 21 trading days of prices. Choose an earlier start date.")
    st.stop()

# Models expect the column order used in training, whatever order the API returns
latest = transformed.select(FEATURE_COLUMNS).tail(1).to_numpy()
model = load_model(ticker)
goes_up = model.predict(latest)[0] == 1
confidence = int(max(model.predict_proba(latest)[0]) * 100)
model_name = {"LogisticRegression": "logistic regression",
              "RandomForestClassifier": "random forest"}.get(type(model).__name__, "model")

closes = raw_prices.select(
    pl.col("Date").str.to_date("%Y-%m-%d"),
    pl.col("Adjusted Closing Price").cast(pl.Float64).alias("Close"),
).sort("Date")
last_day, last_close = closes.row(-1)

st.html(f"""
<p class="answer">{"▲" if goes_up else "▼"} {company} is more likely to {"rise" if goes_up else "fall"}
on the {"next trading day" if is_live else f"trading day after {last_day:%-d %B %Y}"} ({confidence}%).</p>
<p class="answer-detail">Based on the {last_day:%-d %B %Y} close of ${last_close:,.2f}, using
{"live" if is_live else "saved"} prices. In the test year, this {model_name} model was right on
{run_backtest(ticker).accuracy:.0f}% of days.</p>
""")
if not is_live:
    st.info("Live SimFin prices are unavailable right now, so this uses the most recent saved prices.")

st.altair_chart(price_history(closes), width="stretch")

with st.expander("Prices used"):
    st.dataframe(raw_prices.sort("Date", descending=True).to_pandas(), hide_index=True, width="stretch")
with st.expander("What the model sees"):
    st.caption("The same prices with added signals, each scaled from 0 to 1. The first row is the day it predicts from.")
    st.dataframe(transformed.sort("Date", descending=True).to_pandas(), hide_index=True, width="stretch")

st.caption("A student project. Not investment advice.")
