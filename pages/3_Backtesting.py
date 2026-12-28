import polars as pl
import streamlit as st

from src.backtest import COMPANIES, run_backtest
from src.charts import portfolio_value

st.title("Backtest")

pick, capital = st.columns([2, 1])
ticker = pick.selectbox("Company", list(COMPANIES), index=list(COMPANIES).index("TSLA"),
                        format_func=lambda t: f"{COMPANIES[t]} ({t})")
initial_cash = capital.number_input("Starting capital ($)", value=10000, min_value=1000, step=1000)

result = run_backtest(ticker, initial_cash)
history = result.history
gap = result.strategy_return - result.hold_return
verdict = "beat" if gap > 0 else "trailed"

st.html(f"""
<p class="answer">The model {verdict} buying and holding {COMPANIES[ticker]} by {abs(gap):.1f} points.</p>
<p class="answer-detail">{history['Date'].min():%-d %B %Y} to {history['Date'].max():%-d %B %Y},
{len(history)} trading days the model never trained on.</p>
""")

st.altair_chart(portfolio_value(history, initial_cash), width="stretch")

a, b, c, d = st.columns(4)
a.metric("Model strategy", f"{result.strategy_return:+.2f}%")
b.metric("Buy and hold", f"{result.hold_return:+.2f}%")
c.metric("Final value", f"${history['strategy'][-1]:,.0f}")
actions = history["action"].to_list()
d.metric("Buys / sells", f"{actions.count('Buy')} / {actions.count('Sell')}")

with st.expander("How the strategy works"):
    st.markdown("""
- **Buy** one share when the model gives at least a 50% chance of a rise.
- **Sell** one share when the chance is below 50% and we own any.
- **Hold** when there isn't enough cash to buy, or nothing to sell.

Buy and hold spends as much as possible on day one and waits. Neither includes trading costs.
""")

trades = history.filter(pl.col("action") != "Hold").reverse()
st.subheader(f"All {len(trades)} trades")
st.dataframe(
    trades.select(
        pl.col("Date"),
        pl.col("action").alias("Action"),
        pl.col("price").alias("Price"),
        (pl.col("probability_up") * 100).alias("Chance of a rise"),
        pl.col("cash").alias("Cash"),
        pl.col("strategy").alias("Portfolio"),
    ).to_pandas(),
    hide_index=True,
    height=400,
    width="stretch",
    column_config={
        "Date": st.column_config.DateColumn(format="D MMM YYYY"),
        "Price": st.column_config.NumberColumn(format="dollar"),
        "Chance of a rise": st.column_config.NumberColumn(format="%.0f%%"),
        "Cash": st.column_config.NumberColumn(format="dollar"),
        "Portfolio": st.column_config.NumberColumn(format="dollar"),
    },
)
