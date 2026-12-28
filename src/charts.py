"""Shared chart styling."""

import altair as alt
import polars as pl

STRATEGY = "#4CC2E8"
HOLD = "#F0A54A"
TEXT = "#E8EEF6"
MUTED = "#B4C3D6"
GRID = "#263953"
SERIES = alt.Scale(domain=["Model strategy", "Buy and hold"], range=[STRATEGY, HOLD])


def style(chart: alt.Chart, height: int) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domain=False,
                        ticks=False, labelFontSize=13, labelPadding=8)
        .configure_legend(labelColor=TEXT, labelFontSize=14, orient="top", title=None)
    )


def returns_comparison(results: pl.DataFrame) -> alt.Chart:
    """One row per company: the two returns, joined by a line."""
    order = results["company"].to_list()
    y = alt.Y("company:N", sort=order, title=None,
              axis=alt.Axis(labelFontSize=15, labelColor=TEXT, grid=False, labelLimit=200))
    x_axis = alt.Axis(labelExpr="(datum.value > 0 ? '+' : '') + datum.value + '%'", tickCount=6)

    zero = alt.Chart(pl.DataFrame({"x": [0]}).to_pandas()).mark_rule(color=MUTED).encode(x="x:Q")
    gap = alt.Chart(results.to_pandas()).mark_rule(strokeWidth=4, color="#3A5274").encode(
        y=y, x=alt.X("Model strategy:Q", title="Return over the test year", axis=x_axis),
        x2="Buy and hold:Q",
    )
    points = (
        results.unpivot(index="company", on=["Model strategy", "Buy and hold"],
                        variable_name="approach", value_name="return")
        .with_columns(pl.format("{}%", pl.col("return").round(1)).alias("label"))
    )
    dots = alt.Chart(points.to_pandas()).mark_circle(size=230, opacity=1).encode(
        y=y, x="return:Q", color=alt.Color("approach:N", scale=SERIES),
        tooltip=[alt.Tooltip("company:N", title="Company"),
                 alt.Tooltip("approach:N", title="Approach"),
                 alt.Tooltip("label:N", title="Return")],
    )
    return style(zero + gap + dots, 300)


def portfolio_value(history: pl.DataFrame, initial_cash: float) -> alt.Chart:
    data = (
        history.rename({"strategy": "Model strategy", "hold": "Buy and hold"})
        .unpivot(index="Date", on=["Model strategy", "Buy and hold"],
                 variable_name="approach", value_name="value")
        .to_pandas()
    )
    x = alt.X("Date:T", title=None, axis=alt.Axis(format="%b %Y", grid=False, tickCount="month",
                                                 labelOverlap=True))
    y = alt.Y("value:Q", title=None, scale=alt.Scale(zero=False),
              axis=alt.Axis(format="$,.0f", tickCount=5))
    lines = alt.Chart(data).mark_line(strokeWidth=2.5).encode(
        x=x, y=y, color=alt.Color("approach:N", scale=SERIES),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"),
                 alt.Tooltip("approach:N", title="Approach"),
                 alt.Tooltip("value:Q", title="Value", format="$,.2f")],
    )
    start = alt.Chart(pl.DataFrame({"y": [initial_cash]}).to_pandas()).mark_rule(
        color=MUTED, strokeDash=[4, 4]).encode(y="y:Q")
    return style(start + lines, 380)


def price_history(prices: pl.DataFrame) -> alt.Chart:
    line = alt.Chart(prices.to_pandas()).mark_line(strokeWidth=2.5, color=STRATEGY).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%d %b", grid=False, tickCount=6)),
        y=alt.Y("Close:Q", title=None, scale=alt.Scale(zero=False),
                axis=alt.Axis(format="$,.0f", tickCount=5)),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"),
                 alt.Tooltip("Close:Q", title="Adjusted close", format="$,.2f")],
    )
    return style(line, 300)
