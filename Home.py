"""Streamlit entry point: page setup, shared styles and navigation."""

import streamlit as st

st.set_page_config(page_title="Daily Trading System", page_icon="📈", layout="wide")

st.html("""
<style>
.block-container { max-width: 1120px; padding-top: 5rem; }
.stApp { font-variant-numeric: tabular-nums; }
.answer { font-size: 1.9rem; font-weight: 600; line-height: 1.25; letter-spacing: -0.01em;
          margin: .5rem 0 .4rem; }
.answer-detail { font-size: 1.05rem; color: #B4C3D6; margin: 0; }
</style>
""")

st.navigation(
    [
        st.Page("pages/1_Overview.py", title="Overview", default=True),
        st.Page("pages/2_Go_Live.py", title="Next-day prediction"),
        st.Page("pages/3_Backtesting.py", title="Backtest"),
    ],
    position="top",
).run()
