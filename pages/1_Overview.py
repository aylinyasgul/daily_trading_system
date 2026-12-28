import polars as pl
import streamlit as st

from src.backtest import COMPANIES, run_backtest
from src.charts import returns_comparison


@st.cache_data(show_spinner="Running the backtests")
def all_results() -> pl.DataFrame:
    rows = []
    for ticker, company in COMPANIES.items():
        result = run_backtest(ticker)
        rows.append({"company": company, "Model strategy": result.strategy_return,
                     "Buy and hold": result.hold_return})
    return pl.DataFrame(rows).with_columns(
        (pl.col("Model strategy") - pl.col("Buy and hold")).alias("gap")
    ).sort("gap", descending=True)


results = all_results()
wins = results.filter(pl.col("gap") > 0)["company"].to_list()

st.title("Can a simple model beat buying and holding?")
st.html(f"""
<p class="answer">In our test year, it did for {len(wins)} of {len(results)} stocks.</p>
<p class="answer-detail">Each day a model predicts whether the price will rise or fall, then buys or
sells one share. We compared that with putting $10,000 into the stock on day one and waiting.</p>
""")

st.altair_chart(returns_comparison(results), width="stretch")
st.caption("April 2024 to March 2025, data the models never trained on. Trading costs are not included.")

with st.container(horizontal=True, gap="medium"):
    st.page_link("pages/3_Backtesting.py", label="Explore the backtest", icon=":material/show_chart:")
    st.page_link("pages/2_Go_Live.py", label="Predict the next day", icon=":material/online_prediction:")

st.divider()

how, team = st.columns([1.5, 1], gap="large")
with how:
    st.subheader("How it works")
    st.markdown("""
1. **Collect.** Five years of daily prices from SimFin are cleaned with Polars and turned into signals
   such as moving averages, volatility and recent returns.
2. **Train.** Logistic regression and random forest compete for each stock, and the better one is kept.
3. **Predict.** The app applies the same steps to the latest prices and predicts the next trading day.
""")
with team:
    st.subheader("Team")
    st.markdown("""
Martin Sebastian Schneider Vaquero  
Francisco Javier Santiago Concha Bambach  
Aylin Yasgul  
Qiufeng Cai  
Bader Al Eisa
""")
    st.caption("Claude Code helped with ideas, structure, debugging and learning during the project.")

st.caption("A student project at IE University. Not investment advice. "
           "[Code on GitHub](https://github.com/aylinyasgul/daily_trading_system)")
