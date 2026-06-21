"""
Shared backtest scaffolding for single-pattern report pages
===========================================================
Common trade model + HTML report builder so each pattern page only has to
supply: a detector function, a draw callback, and a trade direction.

Trade model (ATR units):
  bull  -> enter at breakout close,  TP +2 ATR, SL -1 ATR
  bear  -> enter at breakdown close, TP -2 ATR, SL +1 ATR  (short)
  horizon 15 bars.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objs as go

from patternscan.data_fetcher import fetch_stock_data


FORWARD_BARS = 15
TP_ATR_MULT = 2.0
SL_ATR_MULT = 1.0

DEFAULT_TICKERS = [
    "NVDA", "AAPL", "MSFT", "INTC", "PYPL", "PFE",
    "KO", "JNJ", "PG", "XOM", "TSLA", "AMD", "COIN",
]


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
    entry_idx: int
    win: Optional[bool] = None
    pnl_atr: float = 0.0


def evaluate_trade(df: pd.DataFrame, idx: int, atr_series: pd.Series,
                   direction: str) -> Trade:
    n = len(df)
    t = Trade(entry_idx=idx)
    if idx is None or idx >= n - 1:
        return t
    entry = float(df["Close"].iloc[idx])
    atr = float(atr_series.iloc[idx])
    if atr <= 0:
        return t
    last = min(idx + FORWARD_BARS, n - 1)
    bull = direction == "bull"
    tp = entry + TP_ATR_MULT * atr if bull else entry - TP_ATR_MULT * atr
    sl = entry - SL_ATR_MULT * atr if bull else entry + SL_ATR_MULT * atr
    for b in range(idx + 1, last + 1):
        hi, lo = float(df["High"].iloc[b]), float(df["Low"].iloc[b])
        hit_tp = hi >= tp if bull else lo <= tp
        hit_sl = lo <= sl if bull else hi >= sl
        if hit_tp and hit_sl:                 # ambiguous -> assume stop
            t.win, t.pnl_atr = False, -SL_ATR_MULT
            return t
        if hit_tp:
            t.win, t.pnl_atr = True, TP_ATR_MULT
            return t
        if hit_sl:
            t.win, t.pnl_atr = False, -SL_ATR_MULT
            return t
    raw = (float(df["Close"].iloc[last]) - entry) / atr
    t.pnl_atr = raw if bull else -raw
    t.win = t.pnl_atr > 0
    return t


@dataclass
class Hit:
    ticker: str
    regime: str
    pattern: dict
    trade: Trade


def run_scan(tickers, period, detect_fn: Callable, entry_idx_fn: Callable,
             direction):
    """detect_fn(df) -> list[pattern dict]; entry_idx_fn(pattern) -> int|None.

    direction may be a str ("bull"/"bear") or a callable(pattern) -> str.
    """
    dir_fn = direction if callable(direction) else (lambda p: direction)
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
        for p in detect_fn(df):
            idx = entry_idx_fn(p)
            if idx is None:
                continue
            hits.append(Hit(t, regimes[t], p, evaluate_trade(df, idx, atr, dir_fn(p))))
            n_here += 1
        print(f"  {t:<6} {regimes[t]:<9} {n_here} detection(s)")
    return hits, frames, regimes, errors


def line(fig, df, xs, ys, color, width=2, dash=None):
    fig.add_scatter(x=[df["Date"][int(i)] for i in xs], y=list(ys), mode="lines",
                    line=dict(color=color, width=width, dash=dash), showlegend=False)


def markers(fig, df, xs, ys, color, symbol="diamond", size=9):
    fig.add_scatter(x=[df["Date"][int(i)] for i in xs], y=list(ys), mode="markers",
                    marker=dict(color=color, size=size, symbol=symbol),
                    showlegend=False)


def star(fig, df, idx, win):
    color = "lime" if win is True else ("red" if win is False else "yellow")
    fig.add_scatter(x=[df["Date"][int(idx)]], y=[df["Close"][int(idx)]],
                    mode="markers",
                    marker=dict(color=color, size=14, symbol="star",
                                line=dict(width=1, color="white")),
                    showlegend=False)


def _figure(name, regime, df, rows, draw_fn, entry_idx_fn):
    fig = go.Figure(data=[go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price")])
    for h in rows:
        draw_fn(fig, df, h.pattern)
        star(fig, df, entry_idx_fn(h.pattern), h.trade.win)
    wins = sum(1 for h in rows if h.trade.win is True)
    fig.update_layout(
        title=dict(text=f"{name} — {regime.upper()} · {len(rows)} · "
                        f"{wins}/{len(rows)} wins", font=dict(size=14)),
        template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=46, b=20), height=420,
        xaxis=dict(type="date", rangebreaks=[dict(bounds=["sat", "mon"])]))
    return fig


def write_report(title, subtitle, hits, frames, regimes, errors,
                 out_path: Path, draw_fn, entry_idx_fn, direction):
    n = len(hits)
    wins = sum(1 for h in hits if h.trade.win is True)
    exp = np.mean([h.trade.pnl_atr for h in hits]) if hits else 0.0
    side = "SHORT" if direction == "bear" else "LONG"

    parts = [
        f"<html><head><meta charset='utf-8'><title>{title}</title>",
        "<style>body{background:#111;color:#eee;font-family:system-ui,sans-serif;"
        "margin:24px}h1{font-size:24px}h2{font-size:16px;color:#9ad;margin-top:28px}"
        ".chart{margin-bottom:22px}.skip{color:#888;font-size:12px}"
        ".kpi{font-size:14px;color:#bbb;margin:8px 0 20px}"
        ".win{color:#4caf50}.loss{color:#e57373}</style></head><body>",
        f"<h1>{title}</h1>",
        f"<p class='skip'>{subtitle}</p>" if subtitle else "",
        f"<div class='kpi'>{n} detections · {100*wins/n:.0f}% win · "
        f"<span class='{'win' if exp>0 else 'loss'}'>{exp:+.2f} ATR</span> expectancy "
        f"({side}, TP 2 / SL 1 ATR, 15-bar horizon)</div>" if n else
        "<div class='kpi'>No detections.</div>",
    ]

    by_ticker: Dict[str, List[Hit]] = {}
    for h in hits:
        by_ticker.setdefault(h.ticker, []).append(h)

    include_js = True
    for tk, rows in by_ticker.items():
        parts.append(f"<h2>{tk} — {regimes[tk].upper()} · {len(rows)} detection(s)</h2>")
        fig = _figure(tk, regimes[tk], frames[tk], rows, draw_fn, entry_idx_fn)
        parts.append("<div class='chart'>" + fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if include_js else False) + "</div>")
        include_js = False

    if errors:
        parts.append("<p class='skip'>Errors: " +
                     ", ".join(f"{k}: {v}" for k, v in errors.items()) + "</p>")
    parts.append("</body></html>")
    out_path.write_text("\n".join(parts), encoding="utf-8")
