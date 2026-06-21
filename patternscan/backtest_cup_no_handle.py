"""
Cup Without Handle — single-pattern backtest page (curvature-first)
==================================================================
One dedicated HTML page for the Cup Without Handle pattern only, using the
curvature-first detector (cup_without_handle_curved.py). The magenta curve on
each chart is the literal fitted parabola the detector validated — detection
and plot are the same curve.

Each detection draws:
  - magenta curve   : the fitted bowl (the cup)
  - magenta dashed  : rim resistance, extended to breakout
  - diamonds        : left rim, cup low (vertex), right rim
  - annotation      : R² · curvature · symmetry · depth
  - star            : breakout outcome (lime win / red loss / yellow timeout)

Trade model (ATR units): enter at breakout close, TP +2 ATR, SL -1 ATR, 15-bar horizon.

Run from repo root:
    python -m patternscan.backtest_cup_no_handle
    python -m patternscan.backtest_cup_no_handle --period 5y
"""

import argparse
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objs as go

from patternscan.data_fetcher import fetch_stock_data
from patternscan.cup_without_handle_curved import detect_curved_cup_without_handle


DEFAULT_TICKERS = [
    "NVDA", "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NFLX",
    "JNJ", "KO", "PG", "XOM", "CAT", "HD", "CSCO", "TSLA", "AMD",
]

FORWARD_BARS = 15
TP_ATR_MULT = 2.0
SL_ATR_MULT = 1.0


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
                   axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def classify_market(df: pd.DataFrame) -> str:
    if len(df) < 2:
        return "sideways"
    net = df["Close"].iloc[-1] / df["Close"].iloc[0] - 1.0
    return "bull" if net > 0.15 else "bear" if net < -0.15 else "sideways"


@dataclass
class Trade:
    breakout_idx: int
    win: Optional[bool] = None
    pnl_atr: float = 0.0


def evaluate_trade(df: pd.DataFrame, bo: int, atr_series: pd.Series) -> Trade:
    n = len(df)
    t = Trade(breakout_idx=bo)
    if bo is None or bo >= n - 1:
        return t
    entry = float(df["Close"].iloc[bo])
    atr = float(atr_series.iloc[bo])
    if atr <= 0:
        return t
    last = min(bo + FORWARD_BARS, n - 1)
    tp, sl = entry + TP_ATR_MULT * atr, entry - SL_ATR_MULT * atr
    for b in range(bo + 1, last + 1):
        hi, lo = float(df["High"].iloc[b]), float(df["Low"].iloc[b])
        if hi >= tp and lo <= sl:
            t.win, t.pnl_atr = False, -SL_ATR_MULT
            return t
        if hi >= tp:
            t.win, t.pnl_atr = True, TP_ATR_MULT
            return t
        if lo <= sl:
            t.win, t.pnl_atr = False, -SL_ATR_MULT
            return t
    t.pnl_atr = (float(df["Close"].iloc[last]) - entry) / atr
    t.win = t.pnl_atr > 0
    return t


@dataclass
class Hit:
    ticker: str
    regime: str
    pattern: dict
    trade: Trade


def run(tickers, period):
    hits: List[Hit] = []
    frames: Dict[str, pd.DataFrame] = {}
    regimes: Dict[str, str] = {}
    errors: Dict[str, str] = {}

    for t in tickers:
        try:
            df = fetch_stock_data(t, "1d", period)
        except Exception as e:
            errors[t] = str(e)
            continue
        if df.empty or len(df) < 80:
            errors[t] = "insufficient data"
            continue
        frames[t] = df
        regimes[t] = classify_market(df)
        atr = compute_atr(df)

        n_here = 0
        for p in detect_curved_cup_without_handle(df)["patterns"]:
            bo = p["points"]["breakout"]["x"]
            hits.append(Hit(t, regimes[t], p, evaluate_trade(df, bo, atr)))
            n_here += 1
        print(f"  {t:<6} {regimes[t]:<9} {n_here} detection(s)")
    return hits, frames, regimes, errors


def build_figure(ticker, regime, df, rows: List[Hit]) -> go.Figure:
    fig = go.Figure(data=[go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price")])

    for h in rows:
        p, trade = h.pattern, h.trade
        pts, meta, curve = p["points"], p["meta"], p["curve"]
        lr, cl, rr, bo = (pts["left_rim"], pts["cup_low"],
                          pts["right_rim"], pts["breakout"])

        # fitted bowl (the cup)
        fig.add_scatter(x=[df["Date"][i] for i in curve["x"]], y=curve["y"],
                        mode="lines", line=dict(color="magenta", width=3),
                        showlegend=False)
        # rim resistance, extended to breakout
        rim_y = max(lr["y"], rr["y"])
        fig.add_scatter(x=[df["Date"][lr["x"]], df["Date"][bo["x"]]],
                        y=[rim_y, rim_y], mode="lines",
                        line=dict(color="magenta", dash="dash", width=1.5),
                        showlegend=False)
        # rim + cup-low diamonds
        fig.add_scatter(
            x=[df["Date"][lr["x"]], df["Date"][cl["x"]], df["Date"][rr["x"]]],
            y=[lr["y"], cl["y"], rr["y"]], mode="markers",
            marker=dict(size=10, symbol="diamond", color="magenta"),
            showlegend=False)
        # quality readout near the cup low
        fig.add_annotation(
            x=df["Date"][cl["x"]], y=cl["y"],
            text=(f"R²={meta['curve_r2']:.2f} · curv={meta['curvature']:.2f} · "
                  f"sym={meta['symmetry']:.2f} · depth={meta['cup_depth_pct']:.0%}"),
            showarrow=False, yshift=-16, font=dict(size=10, color="#9ad"))
        # breakout outcome
        color = "lime" if trade.win else ("red" if trade.win is False else "yellow")
        fig.add_scatter(x=[df["Date"][bo["x"]]], y=[bo["y"]], mode="markers",
                        marker=dict(color=color, size=14, symbol="star",
                                    line=dict(width=1, color="white")),
                        showlegend=False)

    wins = sum(1 for h in rows if h.trade.win is True)
    fig.update_layout(
        title=dict(text=f"{ticker} — {regime.upper()} · {len(rows)} cup(s) · "
                        f"{wins}/{len(rows)} wins", font=dict(size=14)),
        template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=46, b=20), height=420,
        xaxis=dict(type="date", rangebreaks=[dict(bounds=["sat", "mon"])]))
    return fig


def write_html(hits, frames, regimes, errors, out_path):
    n = len(hits)
    wins = sum(1 for h in hits if h.trade.win is True)
    exp = np.mean([h.trade.pnl_atr for h in hits]) if hits else 0.0

    parts = [
        "<html><head><meta charset='utf-8'><title>Cup Without Handle Backtest</title>",
        "<style>body{background:#111;color:#eee;font-family:system-ui,sans-serif;"
        "margin:24px}h1{font-size:24px}h2{font-size:16px;color:#9ad;margin-top:28px}"
        ".chart{margin-bottom:22px}.skip{color:#888;font-size:12px}"
        ".kpi{font-size:14px;color:#bbb;margin:8px 0 20px}"
        ".win{color:#4caf50}.loss{color:#e57373}</style></head><body>",
        "<h1>Cup Without Handle — Curvature-First</h1>",
        "<p class='skip'>The magenta curve is the literal fitted parabola the "
        "detector validated — detection and plot are the same curve.</p>",
        f"<div class='kpi'>{n} detections · {100*wins/n:.0f}% win · "
        f"<span class='{'win' if exp>0 else 'loss'}'>{exp:+.2f} ATR</span> expectancy "
        f"(TP +2 / SL -1 ATR, 15-bar horizon)</div>" if n else
        "<div class='kpi'>No detections.</div>",
    ]

    by_ticker: Dict[str, List[Hit]] = {}
    for h in hits:
        by_ticker.setdefault(h.ticker, []).append(h)

    include_js = True
    for tk, rows in by_ticker.items():
        parts.append(f"<h2>{tk} — {regimes[tk].upper()} · {len(rows)} detection(s)</h2>")
        fig = build_figure(tk, regimes[tk], frames[tk], rows)
        parts.append("<div class='chart'>" + fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if include_js else False) + "</div>")
        include_js = False

    if errors:
        parts.append("<p class='skip'>Errors: " +
                     ", ".join(f"{k}: {v}" for k, v in errors.items()) + "</p>")
    parts.append("</body></html>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--period", default="5y")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    print(f"\nCup Without Handle — scanning {len(tickers)} tickers over {args.period}...")
    hits, frames, regimes, errors = run(tickers, args.period)
    print(f"\nTotal: {len(hits)} detections")

    out = Path(__file__).resolve().parent / "cup_without_handle_report.html"
    write_html(hits, frames, regimes, errors, out)
    print(f"Report written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
