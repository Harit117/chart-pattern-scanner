"""
Falling Wedge — Multi-Stock Backtest
=====================================
Runs the falling-wedge detector across a basket of stocks spanning different
market regimes (bull / bear / sideways), simulates the bullish-breakout trade
(enter at breakout, TP = +tp_atr_mult ATR, SL = -sl_atr_mult ATR, forward
horizon), and reports how the pattern performs in each regime.

A falling wedge is a bullish REVERSAL, so — unlike the ascending triangle —
it should show up more in down/bear stretches and break upward out of them.

A chart is produced ONLY for tickers where at least one pattern was detected.

Run from the repo root:
    python -m patternscan.backtest_falling_wedge
    python -m patternscan.backtest_falling_wedge --tickers NVDA,PYPL,KO --period 2y
"""

import argparse
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objs as go

from patternscan.data_fetcher import fetch_stock_data
from patternscan.falling_wedge import detect_falling_wedge, FallingWedgeConfig, _compute_atr


DEFAULT_TICKERS = [
    "NVDA", "AAPL", "MSFT",     # tend to trend up
    "INTC", "PYPL", "PFE",      # have spent long stretches trending down
    "KO", "JNJ", "PG", "XOM",   # defensive / range-bound
    "TSLA", "AMD", "COIN",      # high volatility
]

# Trade model (mirrors the ascending-triangle backtest for comparability)
FORWARD_BARS = 15
TP_ATR_MULT = 2.0
SL_ATR_MULT = 1.0


# ─────────────────────────────────────────────
# Regime classification
# ─────────────────────────────────────────────

def classify_market(df: pd.DataFrame) -> str:
    if len(df) < 2:
        return "sideways"
    net = df["Close"].iloc[-1] / df["Close"].iloc[0] - 1.0
    if net > 0.15:
        return "bull"
    if net < -0.15:
        return "bear"
    return "sideways"


# ─────────────────────────────────────────────
# Trade simulation
# ─────────────────────────────────────────────

@dataclass
class Trade:
    breakout_idx: int
    win: Optional[bool] = None
    pnl_atr: float = 0.0
    max_gain_atr: float = 0.0
    max_loss_atr: float = 0.0


def evaluate_trade(df: pd.DataFrame, breakout_idx: int, atr_series) -> Trade:
    n = len(df)
    entry = float(df["Close"].iloc[breakout_idx])
    atr = float(atr_series.iloc[breakout_idx])
    t = Trade(breakout_idx=breakout_idx)
    if atr <= 0:
        return t

    tp = entry + TP_ATR_MULT * atr
    sl = entry - SL_ATR_MULT * atr
    last = min(breakout_idx + FORWARD_BARS, n - 1)

    highs = df["High"].iloc[breakout_idx + 1:last + 1]
    lows = df["Low"].iloc[breakout_idx + 1:last + 1]
    t.max_gain_atr = float((highs.max() - entry) / atr) if len(highs) else 0.0
    t.max_loss_atr = float((lows.min() - entry) / atr) if len(lows) else 0.0

    for b in range(breakout_idx + 1, last + 1):
        hi, lo = float(df["High"].iloc[b]), float(df["Low"].iloc[b])
        hit_tp, hit_sl = hi >= tp, lo <= sl
        if hit_tp and hit_sl:
            t.win, t.pnl_atr = False, -SL_ATR_MULT
            return t
        if hit_tp:
            t.win, t.pnl_atr = True, TP_ATR_MULT
            return t
        if hit_sl:
            t.win, t.pnl_atr = False, -SL_ATR_MULT
            return t

    exit_px = float(df["Close"].iloc[last])
    t.pnl_atr = (exit_px - entry) / atr
    t.win = t.pnl_atr > 0
    return t


# ─────────────────────────────────────────────
# Per-ticker run
# ─────────────────────────────────────────────

@dataclass
class TickerResult:
    ticker: str
    regime: str
    df: pd.DataFrame
    patterns: List[dict]
    trades: List[Trade] = field(default_factory=list)
    error: Optional[str] = None


def run_ticker(ticker: str, period: str) -> TickerResult:
    try:
        df = fetch_stock_data(ticker, interval="1d", period=period)
    except Exception as e:
        return TickerResult(ticker, "?", pd.DataFrame(), [], error=str(e))

    if df.empty or len(df) < 80:
        return TickerResult(ticker, "?", df, [], error="insufficient data")

    regime = classify_market(df)
    cfg = FallingWedgeConfig()
    result = detect_falling_wedge(df, cfg)
    patterns = result["patterns"]

    atr = _compute_atr(df, cfg.atr_period)
    trades = [evaluate_trade(df, p["points"]["breakout"]["x"], atr)
              for p in patterns]

    return TickerResult(ticker, regime, df, patterns, trades)


# ─────────────────────────────────────────────
# Plotting (only when patterns exist)
# ─────────────────────────────────────────────

def build_figure(res: TickerResult) -> go.Figure:
    df = res.df
    fig = go.Figure(data=[go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price")])

    for p, trade in zip(res.patterns, res.trades):
        lines, pts, meta = p["lines"], p["points"], p["meta"]
        res_l, sup_l = lines["resistance"], lines["support"]

        # falling resistance line
        r_x = np.arange(res_l["start_idx"], res_l["end_idx"] + 1)
        r_y = res_l["slope"] * r_x + res_l["intercept"]
        fig.add_scatter(x=[df["Date"][i] for i in r_x], y=r_y, mode="lines",
                        line=dict(color="red", width=2), showlegend=False)

        # falling support line
        s_x = np.arange(sup_l["start_idx"], sup_l["end_idx"] + 1)
        s_y = sup_l["slope"] * s_x + sup_l["intercept"]
        fig.add_scatter(x=[df["Date"][i] for i in s_x], y=s_y, mode="lines",
                        line=dict(color="lime", width=2), showlegend=False)

        # shaded wedge envelope (over the overlapping span)
        o_s = max(res_l["start_idx"], sup_l["start_idx"])
        o_e = min(res_l["end_idx"], sup_l["end_idx"])
        o_x = np.arange(o_s, o_e + 1)
        if len(o_x) > 1:
            o_d = [df["Date"][i] for i in o_x]
            fig.add_trace(go.Scatter(
                x=o_d + o_d[::-1],
                y=list(res_l["slope"] * o_x + res_l["intercept"]) +
                  list((sup_l["slope"] * o_x + sup_l["intercept"])[::-1]),
                fill="toself", fillcolor="rgba(255,255,0,0.06)",
                line=dict(color="rgba(0,0,0,0)"), showlegend=False))

        # touches
        fig.add_scatter(x=[df["Date"][t["x"]] for t in pts["resistance_touches"]],
                        y=[t["y"] for t in pts["resistance_touches"]],
                        mode="markers",
                        marker=dict(symbol="triangle-down", color="red", size=9),
                        showlegend=False)
        fig.add_scatter(x=[df["Date"][t["x"]] for t in pts["support_touches"]],
                        y=[t["y"] for t in pts["support_touches"]],
                        mode="markers",
                        marker=dict(symbol="triangle-up", color="cyan", size=9),
                        showlegend=False)

        # quality readout
        fig.add_annotation(
            x=df["Date"][res_l["start_idx"]],
            y=res_l["slope"] * res_l["start_idx"] + res_l["intercept"],
            text=(f"R²(r/s)={meta['resistance_r2']:.2f}/{meta['support_r2']:.2f}"
                  f" · esc={meta['envelope_violation_frac']:.0%}"
                  f" · conv={meta['convergence_ratio']:.2f}"),
            showarrow=False, yshift=16, font=dict(size=10, color="#9ad"))

        # breakout + outcome
        bo = pts["breakout"]
        won = trade.win is True
        color = "lime" if won else ("red" if trade.win is False else "yellow")
        fig.add_scatter(x=[df["Date"][bo["x"]]], y=[bo["y"]], mode="markers",
                        marker=dict(color=color, size=14, symbol="star",
                                    line=dict(width=1, color="white")),
                        showlegend=False)

    wins = sum(1 for t in res.trades if t.win is True)
    n = len(res.patterns)
    title = (f"{res.ticker} — {res.regime.upper()} market · "
             f"{n} wedge{'s' if n != 1 else ''} · {wins}/{n} wins")
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=50, b=20), height=420,
        xaxis=dict(type="date", rangebreaks=[dict(bounds=["sat", "mon"])]))
    return fig


# ─────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────

def print_summary(results: List[TickerResult]):
    print("\n" + "=" * 78)
    print("FALLING WEDGE BACKTEST — PER TICKER")
    print("=" * 78)
    print(f"{'Ticker':<8}{'Market':<10}{'Wedges':>7}{'Wins':>6}{'Win%':>7}"
          f"{'AvgPnL(ATR)':>13}")
    print("-" * 78)
    for r in results:
        if r.error:
            print(f"{r.ticker:<8}{'—':<10}{'—':>7}{'—':>6}{'—':>7}"
                  f"{'  ' + r.error:>13}")
            continue
        n = len(r.patterns)
        wins = sum(1 for t in r.trades if t.win is True)
        wr = f"{100 * wins / n:.0f}%" if n else "—"
        avg = f"{np.mean([t.pnl_atr for t in r.trades]):+.2f}" if n else "—"
        print(f"{r.ticker:<8}{r.regime:<10}{n:>7}{wins:>6}{wr:>7}{avg:>13}")

    print("\n" + "=" * 78)
    print("AGGREGATED BY MARKET TYPE")
    print("=" * 78)
    print(f"{'Market':<12}{'Tickers':>8}{'Wedges':>7}{'Wins':>6}{'Win%':>7}"
          f"{'AvgPnL(ATR)':>13}")
    print("-" * 78)
    for regime in ("bull", "bear", "sideways"):
        rs = [r for r in results if not r.error and r.regime == regime]
        trades = [t for r in rs for t in r.trades]
        n = len(trades)
        if n == 0:
            print(f"{regime:<12}{len(rs):>8}{0:>7}{'—':>6}{'—':>7}{'—':>13}")
            continue
        wins = sum(1 for t in trades if t.win is True)
        avg = np.mean([t.pnl_atr for t in trades])
        print(f"{regime:<12}{len(rs):>8}{n:>7}{wins:>6}"
              f"{100 * wins / n:>6.0f}%{avg:>+13.2f}")

    total = [t for r in results if not r.error for t in r.trades]
    if total:
        tw = sum(1 for t in total if t.win is True)
        print("-" * 78)
        print(f"{'ALL':<12}{'':<8}{len(total):>7}{tw:>6}"
              f"{100 * tw / len(total):>6.0f}%"
              f"{np.mean([t.pnl_atr for t in total]):>+13.2f}")
    print("=" * 78 + "\n")


def write_html(results: List[TickerResult], out_path: Path):
    detected = [r for r in results if not r.error and r.patterns]
    skipped = [r for r in results if not r.error and not r.patterns]

    parts = [
        "<html><head><meta charset='utf-8'><title>Falling Wedge Backtest</title>",
        "<style>body{background:#111;color:#eee;font-family:system-ui,sans-serif;"
        "margin:24px} h1{font-size:22px} .skip{color:#888;font-size:13px;"
        "margin-top:30px} .chart{margin-bottom:36px;border-bottom:1px solid #333;"
        "padding-bottom:8px}</style></head><body>",
        "<h1>Falling Wedge — Multi-Stock Backtest</h1>",
        f"<p>{len(detected)} of {len(detected) + len(skipped)} scanned tickers "
        "produced at least one detected pattern. Charts below show only those.</p>",
    ]
    include_js = True
    for r in detected:
        fig = build_figure(r)
        parts.append("<div class='chart'>" + fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if include_js else False) + "</div>")
        include_js = False
    if skipped:
        names = ", ".join(f"{r.ticker} ({r.regime})" for r in skipped)
        parts.append(f"<div class='skip'>No pattern detected (chart omitted): "
                     f"{names}</div>")
    parts.append("</body></html>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--period", default="2y")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    print(f"\nScanning {len(tickers)} tickers over {args.period} (daily)...")

    results = []
    for t in tickers:
        r = run_ticker(t, args.period)
        flag = (f"ERROR: {r.error}" if r.error
                else f"{len(r.patterns)} pattern(s) - {r.regime}")
        print(f"  {t:<6} {flag}")
        results.append(r)

    print_summary(results)
    out = Path(__file__).resolve().parent / "falling_wedge_report.html"
    write_html(results, out)
    print(f"Report written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
