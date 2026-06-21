"""
Inverse Head & Shoulders — single-pattern backtest page
=======================================================
One dedicated HTML page for the Inverse H&S (bullish reversal) pattern only.

Each detection draws:
  - orange line + diamonds : left shoulder -> head -> right shoulder silhouette
  - white line             : the neckline (extended to the breakout)
  - annotation             : shoulder symmetry / head prominence
  - star                   : breakout outcome (lime win / red loss / yellow timeout)

Trade model (ATR units): enter at breakout close, TP +2 ATR, SL -1 ATR, 15-bar horizon.

Run from repo root:
    python -m patternscan.backtest_inverse_hs
    python -m patternscan.backtest_inverse_hs --tickers NVDA,AAPL --period 2y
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
from patternscan.inverse_head_shoulders import detect_inverse_head_shoulders, InvHSConfig


DEFAULT_TICKERS = [
    "NVDA", "AAPL", "MSFT", "INTC", "PYPL", "PFE",
    "KO", "JNJ", "PG", "XOM", "TSLA", "AMD", "COIN",
]

FORWARD_BARS = 15
TP_ATR_MULT = 2.0
SL_ATR_MULT = 1.0


# ── shared trade helpers ───────────────────────────────────────────────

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


# ── run ────────────────────────────────────────────────────────────────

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
    cfg = InvHSConfig(require_breakout=True)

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
        for p in detect_inverse_head_shoulders(df, cfg)["patterns"]:
            bo = p["meta"].get("breakout_idx")
            if bo is None:
                continue
            hits.append(Hit(t, regimes[t], p, evaluate_trade(df, bo, atr)))
            n_here += 1
        print(f"  {t:<6} {regimes[t]:<9} {n_here} detection(s)")
    return hits, frames, regimes, errors


# ── reporting ──────────────────────────────────────────────────────────

def build_figure(ticker, regime, df, rows: List[Hit]) -> go.Figure:
    fig = go.Figure(data=[go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price")])

    for h in rows:
        p, trade = h.pattern, h.trade
        pts, neck, meta = p["points"], p["lines"]["neckline"], p["meta"]

        # the 5 structural points in chronological order:
        # left shoulder -> left trench -> head -> right trench -> right shoulder
        five = [
            ("LS", pts["left_shoulder"]["x"], pts["left_shoulder"]["y"], "Left Shoulder"),
            ("LT", neck[0]["x"], neck[0]["y"], "Left Trench"),
            ("H",  pts["head"]["x"], pts["head"]["y"], "Head"),
            ("RT", neck[1]["x"], neck[1]["y"], "Right Trench"),
            ("RS", pts["right_shoulder"]["x"], pts["right_shoulder"]["y"], "Right Shoulder"),
        ]
        fx = [f[1] for f in five]
        fy = [f[2] for f in five]

        # full silhouette through all 5 points
        fig.add_scatter(x=[df["Date"][i] for i in fx], y=fy, mode="lines+markers",
                        line=dict(color="orange", width=2),
                        marker=dict(color="orange", size=10, symbol="diamond"),
                        showlegend=False)

        # label each of the 5 points (troughs below, trenches above)
        for tag, xi, yi, _full in five:
            below = tag in ("LS", "H", "RS")
            fig.add_annotation(x=df["Date"][xi], y=yi, text=tag, showarrow=False,
                               yshift=-14 if below else 14,
                               font=dict(size=11, color="#ffd27f"))

        # neckline, extended to the breakout
        bo = meta["breakout_idx"]
        slope = meta["neckline_slope"]
        x0, y0 = neck[0]["x"], neck[0]["y"]
        nx = [x0, max(neck[1]["x"], bo)]
        ny = [y0, y0 + slope * (nx[1] - x0)]
        fig.add_scatter(x=[df["Date"][i] for i in nx], y=ny, mode="lines",
                        line=dict(color="white", width=1.5, dash="dot"),
                        showlegend=False)

        # quality readout near the head
        fig.add_annotation(
            x=df["Date"][pts["head"]["x"]], y=pts["head"]["y"],
            text=(f"sym={meta['shoulder_symmetry']:.2f} · "
                  f"prom={meta['head_prominence']:.0%} · "
                  f"tsym={meta['time_symmetry']:.2f} · "
                  f"drop={meta['prior_decline']:.0%}"),
            showarrow=False, yshift=-30, font=dict(size=10, color="#9ad"))

        # breakout outcome
        color = "lime" if trade.win else ("red" if trade.win is False else "yellow")
        fig.add_scatter(x=[df["Date"][bo]], y=[df["Close"][bo]], mode="markers",
                        marker=dict(color=color, size=14, symbol="star",
                                    line=dict(width=1, color="white")),
                        showlegend=False)

    wins = sum(1 for h in rows if h.trade.win is True)
    fig.update_layout(
        title=dict(text=f"{ticker} — {regime.upper()} · {len(rows)} inv H&S · "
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
        "<html><head><meta charset='utf-8'><title>Inverse H&S Backtest</title>",
        "<style>body{background:#111;color:#eee;font-family:system-ui,sans-serif;"
        "margin:24px}h1{font-size:24px}h2{font-size:16px;color:#9ad;margin-top:28px}"
        ".chart{margin-bottom:22px}.skip{color:#888;font-size:12px}"
        ".kpi{font-size:14px;color:#bbb;margin:8px 0 20px}"
        ".win{color:#4caf50}.loss{color:#e57373}</style></head><body>",
        "<h1>Inverse Head &amp; Shoulders — Bullish Reversal</h1>",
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
    ap.add_argument("--period", default="2y")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    print(f"\nInverse H&S — scanning {len(tickers)} tickers over {args.period}...")
    hits, frames, regimes, errors = run(tickers, args.period)
    print(f"\nTotal: {len(hits)} detections")

    out = Path(__file__).resolve().parent / "inverse_hs_report.html"
    write_html(hits, frames, regimes, errors, out)
    print(f"Report written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
