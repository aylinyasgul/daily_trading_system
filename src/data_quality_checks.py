"""
Market data quality checks on the raw SimFin daily share prices.

Individual extension by Aylin Yasgul. Runs the checks a market data team runs each morning
before prices feed downstream models, and writes an exceptions file plus a summary report.

Usage:  python src/data_quality_checks.py
"""
from pathlib import Path
import polars as pl

RAW = Path("data/us-shareprices-daily-SMALL.csv")
OUT = Path("reports")
STALE_DAYS = 3          # same close for 3+ trading days in a row
JUMP_SIGMAS = 5         # daily move beyond 5x the ticker's rolling 60-day volatility
CALENDAR_SHARE = 0.9    # a date is a trading day if at least 90% of tickers have a price for it


def load(path=RAW):
    return (pl.read_csv(path, separator=";", try_parse_dates=True)
              .rename({"Adj. Close": "AdjClose", "Shares Outstanding": "Shares"})
              .sort(["Ticker", "Date"]))


def check_duplicates(df):
    return (df.filter(pl.struct(["Ticker", "Date"]).is_duplicated())
              .select("Ticker", "Date").with_columns(pl.lit("duplicate row").alias("issue")))


def check_missing_values(df):
    cols = ["Open", "High", "Low", "Close", "Volume"]
    return (df.filter(pl.any_horizontal([pl.col(c).is_null() for c in cols]))
              .select("Ticker", "Date").with_columns(pl.lit("missing price or volume").alias("issue")))


def check_missing_days(df):
    n = df["Ticker"].n_unique()
    calendar = (df.group_by("Date").len().filter(pl.col("len") >= CALENDAR_SHARE * n).select("Date"))
    spans = df.group_by("Ticker").agg(pl.col("Date").min().alias("start"), pl.col("Date").max().alias("end"))
    expected = (spans.join(calendar, how="cross")
                     .filter((pl.col("Date") >= pl.col("start")) & (pl.col("Date") <= pl.col("end")))
                     .select("Ticker", "Date"))
    return (expected.join(df.select("Ticker", "Date"), on=["Ticker", "Date"], how="anti")
                    .with_columns(pl.lit("missing trading day").alias("issue")))


def check_ohlc(df):
    bad = ((pl.col("Low") > pl.min_horizontal("Open", "Close")) |
           (pl.col("High") < pl.max_horizontal("Open", "Close")) |
           (pl.col("Low") <= 0))
    return df.filter(bad).select("Ticker", "Date").with_columns(pl.lit("inconsistent open/high/low/close").alias("issue"))


def check_volume(df):
    return (df.filter(pl.col("Volume") <= 0).select("Ticker", "Date")
              .with_columns(pl.lit("zero or negative volume").alias("issue")))


def check_stale(df):
    run = (df.with_columns((pl.col("Close") != pl.col("Close").shift(1).over("Ticker")).fill_null(True)
                           .cum_sum().over("Ticker").alias("run_id"))
             .with_columns(pl.len().over(["Ticker", "run_id"]).alias("run_len")))
    return (run.filter(pl.col("run_len") >= STALE_DAYS).select("Ticker", "Date")
               .with_columns(pl.lit(f"stale price ({STALE_DAYS}+ days unchanged)").alias("issue")))


def check_jumps(df):
    r = (df.with_columns((pl.col("AdjClose") / pl.col("AdjClose").shift(1).over("Ticker")).log().alias("ret"),
                         (pl.col("Shares") != pl.col("Shares").shift(1).over("Ticker")).alias("shares_changed"))
           .with_columns(pl.col("ret").rolling_std(60).shift(1).over("Ticker").alias("vol60")))
    jumps = r.filter(pl.col("ret").abs() > JUMP_SIGMAS * pl.col("vol60"))
    return jumps.select("Ticker", "Date").with_columns(
        pl.when(jumps["shares_changed"]).then(pl.lit("price jump with share count change (check corporate action)"))
          .otherwise(pl.lit("abnormal price jump")).alias("issue"))


CHECKS = [check_duplicates, check_missing_values, check_missing_days, check_ohlc,
          check_volume, check_stale, check_jumps]


def run(path=RAW):
    df = load(path)
    exceptions = pl.concat([c(df) for c in CHECKS]).sort(["Date", "Ticker"])
    OUT.mkdir(exist_ok=True)
    exceptions.write_csv(OUT / "data_quality_exceptions.csv")
    summary = exceptions.group_by("issue").agg(pl.len().alias("records"),
                                                pl.col("Ticker").n_unique().alias("tickers")).sort("records", descending=True)
    lines = [f"# Data quality report: {path.name}", "",
             f"- Records checked: {df.height:,} across {df['Ticker'].n_unique()} tickers "
             f"({df['Date'].min()} to {df['Date'].max()})",
             f"- Records flagged: {exceptions.height:,} "
             f"({exceptions.select('Ticker', 'Date').unique().height:,} unique ticker-days)", "",
             "| Check | Records flagged | Tickers affected |", "|---|---:|---:|"]
    lines += [f"| {r['issue']} | {r['records']:,} | {r['tickers']} |" for r in summary.iter_rows(named=True)]
    (OUT / "data_quality_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return df, exceptions


if __name__ == "__main__":
    run()
