#!/usr/bin/env python3
"""
Portfolio Performance Dashboard - Web UI
========================================
A friendly browser interface to choose your holdings, set parameters, preview
the metrics and charts, and download a polished Excel + PDF report.

Run it:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

The same analytics engine in `portfolio_report.py` powers this app. Prices come
from Yahoo Finance (yfinance) when available, with an automatic synthetic-data
fallback so the app always works offline.
"""

from __future__ import annotations

import os
import tempfile

import pandas as pd
import streamlit as st

import portfolio_report as pr

st.set_page_config(page_title="Portfolio Performance Dashboard",
                   page_icon=":chart_with_upwards_trend:", layout="wide")

# ---------------------------------------------------------------------------
# Sidebar - parameters
# ---------------------------------------------------------------------------
st.sidebar.title("Settings")
period = st.sidebar.selectbox(
    "History period", ["6mo", "1y", "2y", "3y", "5y"], index=1,
    help="How far back to pull prices.")
rf = st.sidebar.slider(
    "Risk-free rate (annual)", 0.0, 0.10, pr.DEFAULT_RF, 0.005,
    format="%.3f", help="Used in the Sharpe ratio. ~current T-bill yield.")
benchmark = st.sidebar.text_input(
    "Benchmark ticker", value=pr.BENCHMARK,
    help="Comparison line on the growth chart.").strip().upper()
out_name = st.sidebar.text_input("Report file name", value="portfolio_report")
st.sidebar.caption("Prices: Yahoo Finance with synthetic fallback when offline.")

# ---------------------------------------------------------------------------
# Header + editable holdings
# ---------------------------------------------------------------------------
st.title("Portfolio Performance Dashboard")
st.write("Edit your holdings below, tune the settings on the left, then run the "
         "analysis to preview metrics and download your report.")

if "holdings_df" not in st.session_state:
    st.session_state.holdings_df = pd.DataFrame(
        [{"Ticker": t, "Shares": s} for t, s in pr.HOLDINGS.items()])

st.subheader("Your holdings")
edited = st.data_editor(
    st.session_state.holdings_df,
    num_rows="dynamic",
    width="stretch",
    column_config={
        "Ticker": st.column_config.TextColumn("Ticker", required=True,
                                              help="e.g. AAPL"),
        "Shares": st.column_config.NumberColumn("Shares", min_value=0.0,
                                                step=1.0, required=True),
    },
    key="editor",
)

run = st.button("Run analysis", type="primary", width="stretch")


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Fetching prices...")
def load_prices(symbols: tuple, period: str):
    df, source = pr.get_prices(list(symbols), period)
    return df, source


def clean_holdings(df: pd.DataFrame) -> dict:
    out: dict = {}
    for _, row in df.iterrows():
        t = str(row.get("Ticker", "")).strip().upper()
        try:
            sh = float(row.get("Shares", 0) or 0)
        except (TypeError, ValueError):
            sh = 0.0
        if t and sh > 0:
            out[t] = out.get(t, 0) + sh
    return out


if run:
    holdings = clean_holdings(edited)
    if not holdings:
        st.error("Add at least one holding with a positive share count.")
        st.stop()

    pr.BENCHMARK = benchmark  # keep chart label in sync
    symbols = tuple(list(holdings.keys()) +
                    ([benchmark] if benchmark and benchmark not in holdings else []))

    try:
        prices_all, source = load_prices(symbols, period)
    except Exception as exc:
        st.error(f"Could not load prices: {exc}")
        st.stop()

    cols = [t for t in holdings if t in prices_all.columns]
    missing = [t for t in holdings if t not in prices_all.columns]
    if not cols:
        st.error("None of the tickers returned price data. Check the symbols.")
        st.stop()
    if missing:
        st.warning("No data for: " + ", ".join(missing) + " (excluded from report).")

    prices = prices_all[cols]
    holdings = {t: holdings[t] for t in cols}
    bench = prices_all[benchmark] if benchmark in prices_all.columns else None

    value = pr.portfolio_value_series(prices, holdings)
    m = pr.compute_metrics(value, rf)
    hdf = pr.holdings_table(prices, holdings)

    badge = ("Live (Yahoo Finance)" if source.startswith("live")
             else "Synthetic (offline fallback)")
    st.success(f"Analysis complete - Data source: **{badge}** - "
               f"{m.start_date} to {m.end_date}")

    # ---- Metric cards ----
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Return", f"{m.total_return*100:,.2f}%")
    c2.metric("CAGR", f"{m.cagr*100:,.2f}%")
    c3.metric("Volatility (ann.)", f"{m.ann_vol*100:,.2f}%")
    c4.metric("Sharpe Ratio", f"{m.sharpe:.2f}")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Max Drawdown", f"{m.max_drawdown*100:,.2f}%")
    c6.metric("Ending Value", f"${m.end_value:,.0f}")
    c7.metric("Best Day", f"{m.best_day*100:,.2f}%")
    c8.metric("Worst Day", f"{m.worst_day*100:,.2f}%")
    st.caption(f"Max drawdown window: {m.dd_peak_date} to {m.dd_trough_date}")

    # ---- Charts + reports (generate into a temp dir) ----
    tmp = tempfile.mkdtemp()
    charts = pr.make_charts(value, bench, tmp, bench_label=benchmark)
    xlsx_path = os.path.join(tmp, f"{out_name}.xlsx")
    pdf_path = os.path.join(tmp, f"{out_name}.pdf")
    pr.write_excel(xlsx_path, m, hdf, value, prices, charts, source)
    pr.write_pdf(pdf_path, m, hdf, charts, source)

    gc1, gc2 = st.columns([3, 2])
    with gc1:
        st.image(charts["equity"], width="stretch")
        st.image(charts["drawdown"], width="stretch")
    with gc2:
        st.subheader("Holdings")
        st.dataframe(hdf, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Download your report")
    d1, d2 = st.columns(2)
    with open(xlsx_path, "rb") as f:
        d1.download_button("Download Excel (.xlsx)", f.read(),
                           file_name=f"{out_name}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           width="stretch")
    with open(pdf_path, "rb") as f:
        d2.download_button("Download PDF (.pdf)", f.read(),
                           file_name=f"{out_name}.pdf",
                           mime="application/pdf", width="stretch")
else:
    st.info("Set your holdings and click Run analysis to begin.")
