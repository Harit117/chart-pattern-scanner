"""
Curved Cup With Handle — Multi-Stock Backtest (pictorial)
=========================================================
Uses the curvature-first detector (cup_handle_curved.py). The cup drawn on
each chart is the LITERAL fitted parabola that the detector validated — the
same curve, sampled bar-by-bar — so detection and plotting are one and the same.

Bullish breakout trade: enter at breakout, TP +2 ATR, SL -1 ATR, 15-bar horizon.
Charts are produced ONLY for tickers where a cup was detected.

    python -m patternscan.backtest_cup_curved
    python -m patternscan.backtest_cup_curved --period 5y
"""

import argparse
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objs as go

from patternscan.data_fetcher import fetch_stock_data
from patternscan.cup_handle_curved import (
    detect_curved_cup_with_handle, CurvedCupConfig, _compute_atr,
)

DEFAULT_TICKERS = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NFLX",
    "INTC", "PYPL", "PFE", "KO", "JNJ", "PG", "XOM",
    "TSLA", "AMD", "COIN", "CAT", "WMT", "HD", "V", "CSCO",
]

FORWARD_BARS, TP_ATR_MULT, SL_ATR_MULT = 15, 2.0, 1.0


def classify_market(df):
    if len(df) < 2:
        return "sideways"
    net = df["Close"].iloc[-1] / df["Close"].iloc[0] - 1.0
    return "bull" if net > 0.15 else "bear" if net < -0.15 else "sideways"


@dataclass
class Trade:
    win: Optional[bool] = None
    pnl_atr: float = 0.0


def evaluate_trade(df, bo, atr_series) -> Trade:
    n = len(df)
    t = Trade()
    entry, atr = float(df["Close"].iloc[bo]), float(atr_series.iloc[bo])
    if atr <= 0:
        return t
    tp, sl = entry + TP_ATR_MULT * atr, entry - SL_ATR_MULT * atr
    last = min(bo + FORWARD_BARS, n - 1)
    for b in range(bo + 1, last + 1):
        hi, lo = float(df["High"].iloc[b]), float(df["Low"].iloc[b])
        if hi >= tp and lo <= sl:
            t.win, t.pnl_atr = False, -SL_ATR_MULT; return t
        if hi >= tp:
            t.win, t.pnl_atr = True, TP_ATR_MULT; return t
        if lo <= sl:
            t.win, t.pnl_atr = False, -SL_ATR_MULT; return t
    t.pnl_atr = (float(df["Close"].iloc[last]) - entry) / atr
    t.win = t.pnl_atr > 0
    return t


@dataclass
class TickerResult:
    ticker: str
    regime: str
    df: pd.DataFrame
    patterns: List[dict]
    trades: List[Trade]
    error: Optional[str] = None


def run_ticker(ticker, period):
    try:
        df = fetch_stock_data(ticker, "1d", period)
    except Exception as e:
        return TickerResult(ticker, "?", pd.DataFrame(), [], [], error=str(e))
    if df.empty or len(df) < 120:
        return TickerResult(ticker, "?", df, [], [], error="insufficient data")
    regime = classify_market(df)
    cfg = CurvedCupConfig()
    pats = detect_curved_cup_with_handle(df, cfg)["patterns"]
    atr = _compute_atr(df, cfg.atr_period)
    trades = [evaluate_trade(df, p["points"]["breakout"]["x"], atr) for p in pats]
    return TickerResult(ticker, regime, df, pats, trades)


def build_figure(res: TickerResult) -> go.Figure:
    df = res.df
    fig = go.Figure(data=[go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price")])

    for p, trade in zip(res.patterns, res.trades):
        pts, meta, curve = p["points"], p["meta"], p["curve"]
        lr, cl, rr = pts["left_rim"], pts["cup_low"], pts["right_rim"]
        hl, bo = pts["handle_low"], pts["breakout"]

        # THE LITERAL FITTED PARABOLA (detection == plot)
        fig.add_scatter(x=[df["Date"][i] for i in curve["x"]], y=curve["y"],
                        mode="lines", line=dict(color="magenta", width=3,
                                                shape="spline"),
                        name="Cup (fitted curve)", showlegend=False)

        # rim level
        rim = max(lr["y"], rr["y"])
        fig.add_scatter(x=[df["Date"][lr["x"]], df["Date"][bo["x"]]],
                        y=[rim, rim], mode="lines",
                        line=dict(color="magenta", dash="dash", width=1.5),
                        showlegend=False)
        # rim + vertex markers
        fig.add_scatter(
            x=[df["Date"][lr["x"]], df["Date"][cl["x"]], df["Date"][rr["x"]]],
            y=[lr["y"], cl["y"], rr["y"]], mode="markers",
            marker=dict(size=10, symbol="diamond", color="magenta"),
            showlegend=False)
        # handle
        fig.add_scatter(x=[df["Date"][rr["x"]], df["Date"][hl["x"]]],
                        y=[rr["y"], hl["y"]], mode="lines+markers",
                        line=dict(color="orange", width=2),
                        marker=dict(size=8, symbol="diamond", color="orange"),
                        showlegend=False)
        # quality readout
        fig.add_annotation(
            x=df["Date"][cl["x"]], y=cl["y"],
            text=(f"R²={meta['curve_r2']:.2f} · curv={meta['curvature']:.2f}"
                  f" · vtx={meta['vertex_pos']:.2f} · depth={meta['cup_depth_pct']:.0%}"),
            showarrow=False, yshift=-22, font=dict(size=10, color="#d9a"))

        won = trade.win is True
        color = "lime" if won else ("red" if trade.win is False else "yellow")
        fig.add_scatter(x=[df["Date"][bo["x"]]], y=[bo["y"]], mode="markers",
                        marker=dict(color=color, size=15, symbol="star",
                                    line=dict(width=1, color="white")),
                        showlegend=False)

    wins = sum(1 for t in res.trades if t.win is True)
    n = len(res.patterns)
    fig.update_layout(
        title=dict(text=f"{res.ticker} — {res.regime.upper()} · "
                        f"{n} curved cup{'s' if n != 1 else ''} · {wins}/{n} wins",
                   font=dict(size=15)),
        template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=50, b=20), height=430,
        xaxis=dict(type="date", rangebreaks=[dict(bounds=["sat", "mon"])]))
    return fig


def print_summary(results):
    print("\n" + "=" * 72)
    print("CURVED CUP WITH HANDLE — PER TICKER")
    print("=" * 72)
    print(f"{'Ticker':<8}{'Market':<10}{'Cups':>6}{'Wins':>6}{'Win%':>7}{'AvgPnL':>10}")
    print("-" * 72)
    for r in results:
        if r.error or not r.patterns:
            continue
        n = len(r.patterns)
        wins = sum(1 for t in r.trades if t.win is True)
        avg = np.mean([t.pnl_atr for t in r.trades])
        print(f"{r.ticker:<8}{r.regime:<10}{n:>6}{wins:>6}{100*wins/n:>6.0f}%{avg:>+10.2f}")
    total = [t for r in results if not r.error for t in r.trades]
    if total:
        tw = sum(1 for t in total if t.win is True)
        print("-" * 72)
        print(f"{'ALL':<18}{len(total):>6}{tw:>6}{100*tw/len(total):>6.0f}%"
              f"{np.mean([t.pnl_atr for t in total]):>+10.2f}")
    print("=" * 72 + "\n")


def write_html(results, out_path):
    detected = [r for r in results if not r.error and r.patterns]
    skipped = [r for r in results if not r.error and not r.patterns]
    parts = [
        "<html><head><meta charset='utf-8'><title>Curved Cup Backtest</title>",
        "<style>body{background:#111;color:#eee;font-family:system-ui,sans-serif;"
        "margin:24px}h1{font-size:22px}.skip{color:#888;font-size:13px;margin-top:30px}"
        ".chart{margin-bottom:36px;border-bottom:1px solid #333;padding-bottom:8px}"
        "</style></head><body>",
        "<h1>Curved Cup With Handle — Multi-Stock Backtest</h1>",
        "<p>The magenta curve on each chart is the <b>literal fitted parabola</b> "
        "the detector validated — detection and plot are the same curve.</p>",
        f"<p>{len(detected)} of {len(detected)+len(skipped)} scanned tickers "
        "produced at least one curved cup.</p>",
    ]
    include_js = True
    for r in detected:
        parts.append("<div class='chart'>" + build_figure(r).to_html(
            full_html=False,
            include_plotlyjs="cdn" if include_js else False) + "</div>")
        include_js = False
    if skipped:
        parts.append("<div class='skip'>No cup detected: " +
                     ", ".join(f"{r.ticker}" for r in skipped) + "</div>")
    parts.append("</body></html>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--period", default="5y")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    print(f"\nScanning {len(tickers)} tickers over {args.period} (daily)...")
    results = []
    for t in tickers:
        r = run_ticker(t, args.period)
        print(f"  {t:<6} " + (f"ERROR: {r.error}" if r.error
                              else f"{len(r.patterns)} cup(s) - {r.regime}"))
        results.append(r)
    print_summary(results)
    out = Path(__file__).resolve().parent / "cup_with_handle_report.html"
    write_html(results, out)
    print(f"Report written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
