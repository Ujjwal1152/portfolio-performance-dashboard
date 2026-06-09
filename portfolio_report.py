#!/usr/bin/env python3
"""
Portfolio Performance Dashboard
================================
Pulls holdings price history, computes performance metrics (returns, Sharpe
ratio, max drawdown, volatility), and writes a clean Excel workbook and a PDF
report.

Data source:
    * Tries live daily prices from Yahoo Finance via `yfinance`.
    * If the network is unavailable (or yfinance returns nothing), it falls
      back to deterministic, realistic MOCK prices so the report always builds.
    A banner in both reports states which source was used.

Usage:
    python portfolio_report.py
    python portfolio_report.py --period 2y --rf 0.04 --out my_report

Edit the HOLDINGS dict below to set your positions.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# CONFIG — edit your positions here (ticker -> number of shares)
# ----------------------------------------------------------------------------
HOLDINGS: dict[str, float] = {
    "AAPL": 40,
    "MSFT": 25,
    "GOOGL": 15,
    "AMZN": 18,
    "NVDA": 30,
    "JPM": 50,
    "JNJ": 35,
    "VTI": 60,
}

BENCHMARK = "SPY"          # used as comparison line on the equity chart
DEFAULT_PERIOD = "1y"      # 6mo, 1y, 2y, 5y ...
DEFAULT_RF = 0.045         # annual risk-free rate (e.g. ~T-bill yield)
TRADING_DAYS = 252


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
def _period_to_days(period: str) -> int:
    period = period.strip().lower()
    unit = period[-1]
    num = float(period[:-1] or 1)
    mult = {"d": 1, "w": 7, "mo": 30, "m": 30, "y": 365}
    if period.endswith("mo"):
        return int(float(period[:-2]) * 30)
    return int(num * mult.get(unit, 365))


def fetch_live_prices(tickers: list[str], period: str) -> pd.DataFrame | None:
    """Return a DataFrame of adjusted close prices, or None on any failure."""
    try:
        import yfinance as yf
    except ImportError:
        return None
    try:
        data = yf.download(
            tickers, period=period, progress=False, auto_adjust=True
        )
        if data is None or len(data) == 0:
            return None
        close = data["Close"] if "Close" in data else data
        if isinstance(close, pd.Series):
            close = close.to_frame(tickers[0])
        close = close.dropna(how="all").ffill().dropna(how="any")
        if close.empty:
            return None
        return close[tickers]
    except Exception as exc:  # network blocked, bad ticker, etc.
        print(f"[info] live fetch failed ({exc}); using mock data", file=sys.stderr)
        return None


def mock_prices(tickers: list[str], period: str, seed: int = 7) -> pd.DataFrame:
    """Deterministic geometric-Brownian-motion price history."""
    rng = np.random.default_rng(seed)
    n = max(_period_to_days(period) * TRADING_DAYS // 365, 60)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)

    # Plausible per-name annual drift / volatility profiles.
    profile = {
        "AAPL": (0.18, 0.26), "MSFT": (0.20, 0.24), "GOOGL": (0.15, 0.28),
        "AMZN": (0.16, 0.32), "NVDA": (0.45, 0.50), "JPM": (0.10, 0.22),
        "JNJ": (0.06, 0.15), "VTI": (0.10, 0.16), "SPY": (0.10, 0.15),
    }
    cols = {}
    for t in tickers:
        mu, sig = profile.get(t, (0.10, 0.25))
        start = float(rng.uniform(40, 400))
        dt = 1 / TRADING_DAYS
        shocks = rng.normal((mu - 0.5 * sig**2) * dt, sig * np.sqrt(dt), n)
        cols[t] = start * np.exp(np.cumsum(shocks))
    return pd.DataFrame(cols, index=dates)


def get_prices(tickers: list[str], period: str) -> tuple[pd.DataFrame, str]:
    live = fetch_live_prices(tickers, period)
    if live is not None and not live.empty:
        return live, "live (Yahoo Finance)"
    return mock_prices(tickers, period), "mock (synthetic)"


# ----------------------------------------------------------------------------
# METRICS
# ----------------------------------------------------------------------------
@dataclass
class Metrics:
    start_value: float
    end_value: float
    total_return: float
    cagr: float
    ann_vol: float
    sharpe: float
    max_drawdown: float
    dd_peak_date: str
    dd_trough_date: str
    best_day: float
    worst_day: float
    start_date: str
    end_date: str


def portfolio_value_series(prices: pd.DataFrame, holdings: dict[str, float]) -> pd.Series:
    shares = pd.Series(holdings)
    cols = [c for c in prices.columns if c in shares.index]
    return (prices[cols] * shares[cols]).sum(axis=1)


def max_drawdown(series: pd.Series) -> tuple[float, str, str]:
    running_max = series.cummax()
    drawdown = series / running_max - 1.0
    trough = drawdown.idxmin()
    peak = series.loc[:trough].idxmax()
    return float(drawdown.min()), peak.strftime("%Y-%m-%d"), trough.strftime("%Y-%m-%d")


def compute_metrics(value: pd.Series, rf: float) -> Metrics:
    rets = value.pct_change().dropna()
    years = max((value.index[-1] - value.index[0]).days / 365.25, 1e-9)
    total_return = value.iloc[-1] / value.iloc[0] - 1.0
    cagr = (value.iloc[-1] / value.iloc[0]) ** (1 / years) - 1.0
    ann_vol = rets.std() * np.sqrt(TRADING_DAYS)
    ann_ret = rets.mean() * TRADING_DAYS
    sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else float("nan")
    mdd, peak_d, trough_d = max_drawdown(value)
    return Metrics(
        start_value=float(value.iloc[0]),
        end_value=float(value.iloc[-1]),
        total_return=total_return,
        cagr=cagr,
        ann_vol=float(ann_vol),
        sharpe=float(sharpe),
        max_drawdown=mdd,
        dd_peak_date=peak_d,
        dd_trough_date=trough_d,
        best_day=float(rets.max()),
        worst_day=float(rets.min()),
        start_date=value.index[0].strftime("%Y-%m-%d"),
        end_date=value.index[-1].strftime("%Y-%m-%d"),
    )


def holdings_table(prices: pd.DataFrame, holdings: dict[str, float]) -> pd.DataFrame:
    last = prices.iloc[-1]
    first = prices.iloc[0]
    rows = []
    for t, sh in holdings.items():
        if t not in prices.columns:
            continue
        mv = sh * last[t]
        rows.append({
            "Ticker": t,
            "Shares": sh,
            "Start Price": round(float(first[t]), 2),
            "Last Price": round(float(last[t]), 2),
            "Market Value": round(float(mv), 2),
            "Return %": round(float(last[t] / first[t] - 1) * 100, 2),
        })
    df = pd.DataFrame(rows)
    total_mv = df["Market Value"].sum()
    df["Weight %"] = (df["Market Value"] / total_mv * 100).round(2)
    return df.sort_values("Market Value", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# CHARTS
# ----------------------------------------------------------------------------
def make_charts(value: pd.Series, benchmark: pd.Series | None, outdir: str,
                bench_label: str = BENCHMARK) -> dict[str, str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    paths = {}

    # Equity curve (indexed to 100), with benchmark.
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    ax.plot(value.index, value / value.iloc[0] * 100, color="#2563eb", lw=2, label="Portfolio")
    if benchmark is not None:
        ax.plot(benchmark.index, benchmark / benchmark.iloc[0] * 100, color="#9ca3af",
                lw=1.5, ls="--", label=f"{bench_label} (benchmark)")
    ax.set_title("Growth of 100", fontweight="bold")
    ax.legend(frameon=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = f"{outdir}/_chart_equity.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths["equity"] = p

    # Drawdown.
    dd = (value / value.cummax() - 1) * 100
    fig, ax = plt.subplots(figsize=(8, 2.6), dpi=150)
    ax.fill_between(dd.index, dd.values, 0, color="#dc2626", alpha=0.35)
    ax.plot(dd.index, dd.values, color="#dc2626", lw=1)
    ax.set_title("Drawdown (%)", fontweight="bold")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = f"{outdir}/_chart_drawdown.png"
    fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths["drawdown"] = p

    return paths


# ----------------------------------------------------------------------------
# EXCEL
# ----------------------------------------------------------------------------
def write_excel(path: str, m: Metrics, holdings_df: pd.DataFrame, value: pd.Series,
                prices: pd.DataFrame, charts: dict[str, str], source: str) -> None:
    pct = lambda x: x  # noqa: E731
    with pd.ExcelWriter(path, engine="xlsxwriter") as xl:
        wb = xl.book
        title_f = wb.add_format({"bold": True, "font_size": 16, "font_color": "#1e3a8a"})
        sub_f = wb.add_format({"italic": True, "font_color": "#6b7280"})
        hdr_f = wb.add_format({"bold": True, "bg_color": "#1e3a8a", "font_color": "white",
                               "border": 1, "align": "center"})
        label_f = wb.add_format({"bold": True, "bg_color": "#eff6ff", "border": 1})
        pctf = wb.add_format({"num_format": "0.00%", "border": 1})
        moneyf = wb.add_format({"num_format": "$#,##0.00", "border": 1})
        numf = wb.add_format({"num_format": "0.00", "border": 1})
        cellf = wb.add_format({"border": 1})

        # ---- Summary sheet ----
        ws = wb.add_worksheet("Summary")
        ws.hide_gridlines(2)
        ws.set_column("A:A", 26); ws.set_column("B:B", 18)
        ws.write("A1", "Portfolio Performance Report", title_f)
        ws.write("A2", f"{m.start_date} to {m.end_date}  |  data source: {source}", sub_f)

        rows = [
            ("Starting Value", m.start_value, moneyf),
            ("Ending Value", m.end_value, moneyf),
            ("Total Return", m.total_return, pctf),
            ("Annualized Return (CAGR)", m.cagr, pctf),
            ("Annualized Volatility", m.ann_vol, pctf),
            ("Sharpe Ratio", m.sharpe, numf),
            ("Max Drawdown", m.max_drawdown, pctf),
            ("Best Day", m.best_day, pctf),
            ("Worst Day", m.worst_day, pctf),
        ]
        r0 = 4
        ws.write(r0 - 1, 0, "Key Metrics", hdr_f); ws.write(r0 - 1, 1, "", hdr_f)
        for i, (lab, val, fmt) in enumerate(rows):
            ws.write(r0 + i, 0, lab, label_f)
            ws.write(r0 + i, 1, val, fmt)
        dd_row = r0 + len(rows)
        ws.write(dd_row, 0, "Drawdown Window", label_f)
        ws.write(dd_row, 1, f"{m.dd_peak_date} → {m.dd_trough_date}", cellf)

        ws.insert_image("D4", charts["equity"], {"x_scale": 0.62, "y_scale": 0.62})
        ws.insert_image("D22", charts["drawdown"], {"x_scale": 0.62, "y_scale": 0.62})

        # ---- Holdings sheet ----
        hs = wb.add_worksheet("Holdings")
        hs.hide_gridlines(2)
        cols = list(holdings_df.columns)
        widths = {"Ticker": 10, "Shares": 10, "Start Price": 12, "Last Price": 12,
                  "Market Value": 16, "Return %": 11, "Weight %": 11}
        for c, name in enumerate(cols):
            hs.set_column(c, c, widths.get(name, 12))
            hs.write(0, c, name, hdr_f)
        for ri, (_, row) in enumerate(holdings_df.iterrows(), start=1):
            for c, name in enumerate(cols):
                v = row[name]
                if name == "Market Value":
                    hs.write(ri, c, v, moneyf)
                elif name in ("Start Price", "Last Price"):
                    hs.write(ri, c, v, wb.add_format({"num_format": "$#,##0.00", "border": 1}))
                else:
                    hs.write(ri, c, v, cellf)
        # Pie chart of weights.
        chart = wb.add_chart({"type": "pie"})
        n = len(holdings_df)
        chart.add_series({
            "name": "Weight %",
            "categories": ["Holdings", 1, 0, n, 0],
            "values": ["Holdings", 1, cols.index("Weight %"), n, cols.index("Weight %")],
            "data_labels": {"percentage": True},
        })
        chart.set_title({"name": "Allocation by Weight"})
        hs.insert_chart(1, len(cols) + 1, chart, {"x_scale": 1.1, "y_scale": 1.2})

        # ---- Prices sheet ----
        pr = prices.copy()
        pr.index.name = "Date"
        pr.reset_index().to_excel(xl, sheet_name="Prices", index=False)

        # ---- Portfolio value sheet ----
        pv = value.rename("Portfolio Value").to_frame()
        pv.index.name = "Date"
        pv.reset_index().to_excel(xl, sheet_name="Portfolio Value", index=False)


# ----------------------------------------------------------------------------
# PDF
# ----------------------------------------------------------------------------
def write_pdf(path: str, m: Metrics, holdings_df: pd.DataFrame, charts: dict[str, str],
              source: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                    TableStyle, Image)

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], textColor=colors.HexColor("#1e3a8a"))
    sub = ParagraphStyle("sub", parent=styles["Normal"], textColor=colors.HexColor("#6b7280"),
                         fontSize=9)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=colors.HexColor("#1e3a8a"))

    doc = SimpleDocTemplate(path, pagesize=letter, topMargin=0.6 * inch,
                            bottomMargin=0.6 * inch, leftMargin=0.7 * inch,
                            rightMargin=0.7 * inch)
    story = []
    story.append(Paragraph("Portfolio Performance Report", h1))
    story.append(Paragraph(f"{m.start_date} to {m.end_date} &nbsp;|&nbsp; data source: {source}", sub))
    story.append(Spacer(1, 14))

    pc = lambda x: f"{x*100:,.2f}%"  # noqa: E731
    mny = lambda x: f"${x:,.2f}"     # noqa: E731
    metric_rows = [
        ["Starting Value", mny(m.start_value), "Annualized Vol", pc(m.ann_vol)],
        ["Ending Value", mny(m.end_value), "Sharpe Ratio", f"{m.sharpe:.2f}"],
        ["Total Return", pc(m.total_return), "Max Drawdown", pc(m.max_drawdown)],
        ["CAGR", pc(m.cagr), "Best / Worst Day", f"{pc(m.best_day)} / {pc(m.worst_day)}"],
    ]
    t = Table(metric_rows, colWidths=[1.5 * inch, 1.6 * inch, 1.5 * inch, 1.7 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eff6ff")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eff6ff")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (1, 0), (1, -1), [colors.white]),
    ]))
    story.append(t)
    story.append(Paragraph(f"Max drawdown window: {m.dd_peak_date} → {m.dd_trough_date}", sub))
    story.append(Spacer(1, 14))

    story.append(Image(charts["equity"], width=6.8 * inch, height=2.9 * inch))
    story.append(Spacer(1, 6))
    story.append(Image(charts["drawdown"], width=6.8 * inch, height=2.2 * inch))
    story.append(Spacer(1, 14))

    story.append(Paragraph("Holdings", h2))
    data = [list(holdings_df.columns)] + holdings_df.astype(str).values.tolist()
    ht = Table(data, repeatRows=1)
    ht.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
    ]))
    story.append(ht)
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Sharpe uses a risk-free rate set at runtime. Mock data is synthetic and for "
        "demonstration only. Not investment advice.", sub))
    doc.build(story)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Portfolio performance report")
    ap.add_argument("--period", default=DEFAULT_PERIOD, help="e.g. 6mo, 1y, 2y, 5y")
    ap.add_argument("--rf", type=float, default=DEFAULT_RF, help="annual risk-free rate")
    ap.add_argument("--out", default="portfolio_report", help="output filename stem")
    ap.add_argument("--outdir", default=".", help="output directory")
    args = ap.parse_args()

    tickers = list(HOLDINGS.keys())
    all_syms = tickers + ([BENCHMARK] if BENCHMARK not in tickers else [])
    prices_all, source = get_prices(all_syms, args.period)

    prices = prices_all[[t for t in tickers if t in prices_all.columns]]
    bench = prices_all[BENCHMARK] if BENCHMARK in prices_all.columns else None

    value = portfolio_value_series(prices, HOLDINGS)
    metrics = compute_metrics(value, args.rf)
    hdf = holdings_table(prices, HOLDINGS)
    charts = make_charts(value, bench, args.outdir)

    xlsx_path = f"{args.outdir}/{args.out}.xlsx"
    pdf_path = f"{args.outdir}/{args.out}.pdf"
    write_excel(xlsx_path, metrics, hdf, value, prices, charts, source)
    write_pdf(pdf_path, metrics, hdf, charts, source)

    print(f"Data source : {source}")
    print(f"Period      : {metrics.start_date} -> {metrics.end_date}")
    print(f"Total return: {metrics.total_return*100:,.2f}%")
    print(f"CAGR        : {metrics.cagr*100:,.2f}%")
    print(f"Volatility  : {metrics.ann_vol*100:,.2f}%")
    print(f"Sharpe      : {metrics.sharpe:.2f}")
    print(f"Max drawdown: {metrics.max_drawdown*100:,.2f}%")
    print(f"Wrote {xlsx_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
