"""
Ascending Triangle — Multi-Stock Backtest
==========================================
Runs the ascending-triangle detector across a basket of stocks that span
different market regimes (bull / bear / sideways), simulates the trade model
that's already baked into the config (enter at breakout, TP = +tp_atr_mult ATR,
SL = -sl_atr_mult ATR, forward_bars horizon), and reports how the pattern
performs in each regime.

A chart is produced ONLY for tickers where at least one pattern was detected.

Run from the repo root:
    python -m patternscan.backtest_ascending_triangle
    python -m patternscan.backtest_ascending_triangle --tickers NVDA,AAPL,KO --period 2y

Outputs:
    - console summary table (per-ticker + per-regime aggregates)
    - stocks/backtest_report.html  (only non-empty charts)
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
from patternscan.ascending_triangle_detector import (
    detect_ascending_triangles,
    make_config,
    compute_atr,
    AscendingTriangle,
    TriangleConfig,
)


# A basket chosen to span regimes. Each will be classified from its own data,
# so the labels here are just intent — the script reports the measured regime.
DEFAULT_TICKERS = [
    "NVDA", "AAPL", "MSFT",     # tend to trend up
    "INTC", "PYPL", "PFE",      # have spent long stretches trending down
    "KO", "JNJ", "PG", "XOM",   # defensive / range-bound
    "TSLA", "AMD", "COIN",      # high volatility
]


# ─────────────────────────────────────────────
# Regime classification
# ─────────────────────────────────────────────

def classify_market(df: pd.DataFrame) -> str:
    """Label the whole window as bull / bear / sideways from net drift."""
    if len(df) < 2:
        return "sideways"
    net = df["Close"].iloc[-1] / df["Close"].iloc[0] - 1.0
    if net > 0.15:
        return "bull"
    if net < -0.15:
        return "bear"
    return "sideways"


def pick_vol_regime(df: pd.DataFrame) -> str:
    """Choose detector preset from realized volatility (ATR / price)."""
    atr = compute_atr(df, 14)
    rel_vol = float((atr / df["Close"]).tail(60).mean())
    if rel_vol < 0.015:
        return "low_vol"
    if rel_vol < 0.030:
        return "medium_vol"
    return "high_vol"


# ─────────────────────────────────────────────
# Trade simulation (fills the dataclass's empty backtest fields)
# ─────────────────────────────────────────────

def evaluate_trade(df: pd.DataFrame, pat: AscendingTriangle,
                   cfg: TriangleConfig) -> AscendingTriangle:
    """
    Enter at the breakout bar's close. Walk forward up to forward_bars.
    TP = entry + tp_atr_mult*ATR, SL = entry - sl_atr_mult*ATR.
    Whichever is touched first decides the outcome; if neither, settle at the
    final close. Results are written back onto the pattern in ATR units.
    """
    n = len(df)
    entry_idx = pat.breakout_idx
    entry = float(df["Close"].iloc[entry_idx])
    atr = pat.atr_at_breakout or float(compute_atr(df, cfg.atr_period).iloc[entry_idx])
    if atr <= 0:
        pat.win, pat.pnl_atr = None, 0.0
        return pat

    tp = entry + cfg.tp_atr_mult * atr
    sl = entry - cfg.sl_atr_mult * atr
    last = min(entry_idx + cfg.forward_bars, n - 1)

    highs = df["High"].iloc[entry_idx + 1:last + 1]
    lows = df["Low"].iloc[entry_idx + 1:last + 1]

    pat.max_gain_atr = float((highs.max() - entry) / atr) if len(highs) else 0.0
    pat.max_loss_atr = float((lows.min() - entry) / atr) if len(lows) else 0.0

    for b in range(entry_idx + 1, last + 1):
        hi, lo = float(df["High"].iloc[b]), float(df["Low"].iloc[b])
        hit_tp, hit_sl = hi >= tp, lo <= sl
        if hit_tp and hit_sl:
            # both in one bar — assume stop hit first (conservative)
            pat.win, pat.pnl_atr = False, -cfg.sl_atr_mult
            return pat
        if hit_tp:
            pat.win, pat.pnl_atr = True, cfg.tp_atr_mult
            return pat
        if hit_sl:
            pat.win, pat.pnl_atr = False, -cfg.sl_atr_mult
            return pat

    # neither level hit — mark to market at the final close
    exit_px = float(df["Close"].iloc[last])
    pat.pnl_atr = (exit_px - entry) / atr
    pat.win = pat.pnl_atr > 0
    return pat


# ─────────────────────────────────────────────
# Per-ticker run
# ─────────────────────────────────────────────

@dataclass
class TickerResult:
    ticker: str
    regime: str
    vol_regime: str
    df: pd.DataFrame
    patterns: List[AscendingTriangle]
    error: Optional[str] = None


def run_ticker(ticker: str, period: str) -> TickerResult:
    try:
        df = fetch_stock_data(ticker, interval="1d", period=period)
    except Exception as e:
        return TickerResult(ticker, "?", "?", pd.DataFrame(), [], error=str(e))

    if df.empty or len(df) < 80:
        return TickerResult(ticker, "?", "?", df, [], error="insufficient data")

    regime = classify_market(df)
    vol_regime = pick_vol_regime(df)
    cfg = make_config(vol_regime)
    patterns = detect_ascending_triangles(df, cfg)
    for p in patterns:
        evaluate_trade(df, p, cfg)

    return TickerResult(ticker, regime, vol_regime, df, patterns)


# ─────────────────────────────────────────────
# Plotting (only called when patterns exist)
# ─────────────────────────────────────────────

def build_figure(res: TickerResult) -> go.Figure:
    df = res.df
    fig = go.Figure(data=[go.Candlestick(
        x=df["Date"], open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="Price",
    )])

    for p in res.patterns:
        # flat resistance
        fig.add_scatter(
            x=[df["Date"][p.start_idx], df["Date"][p.breakout_idx]],
            y=[p.resistance_level, p.resistance_level], mode="lines",
            line=dict(color="red", width=2), name="Resistance", showlegend=False)
        fig.add_scatter(
            x=[df["Date"][i] for i in p.resistance_touches],
            y=[df["High"][i] for i in p.resistance_touches], mode="markers",
            marker=dict(symbol="triangle-down", color="red", size=9),
            showlegend=False)

        # rising support
        x_range = np.arange(p.start_idx, p.end_idx + 1)
        y_support = p.support_slope * x_range + p.support_intercept
        x_dates = [df["Date"][i] for i in x_range]
        fig.add_scatter(x=x_dates, y=y_support, mode="lines",
                        line=dict(color="lime", width=2), name="Support",
                        showlegend=False)
        fig.add_scatter(
            x=[df["Date"][i] for i in p.support_lows],
            y=[df["Low"][i] for i in p.support_lows], mode="markers",
            marker=dict(symbol="triangle-up", color="cyan", size=9),
            showlegend=False)

        # shaded triangle body
        fig.add_trace(go.Scatter(
            x=x_dates + x_dates[::-1],
            y=list(y_support) + [p.resistance_level] * len(x_dates),
            fill="toself", fillcolor="rgba(128,0,128,0.07)",
            line=dict(color="rgba(0,0,0,0)"), showlegend=False))

        # shape-quality readout near the apex
        fig.add_annotation(
            x=df["Date"][p.end_idx], y=p.resistance_level,
            text=(f"R²={p.support_r2:.2f} · rise={p.rise_ratio:.0%} · "
                  f"pierce={p.support_violation_frac:.0%}"),
            showarrow=False, yshift=14, font=dict(size=10, color="#9ad"))

        # breakout + outcome
        won = p.win is True
        bo_color = "lime" if won else ("red" if p.win is False else "yellow")
        fig.add_scatter(
            x=[df["Date"][p.breakout_idx]], y=[df["Close"][p.breakout_idx]],
            mode="markers",
            marker=dict(color=bo_color, size=14, symbol="star",
                        line=dict(width=1, color="white")),
            name=f"Breakout ({'win' if won else 'loss' if p.win is False else 'flat'})",
            showlegend=False)

        # TP / SL guide lines from the breakout
        entry = float(df["Close"][p.breakout_idx])
        atr = p.atr_at_breakout
        end_date = df["Date"][min(p.breakout_idx + 15, len(df) - 1)]
        fig.add_scatter(x=[df["Date"][p.breakout_idx], end_date],
                        y=[entry + 2 * atr, entry + 2 * atr], mode="lines",
                        line=dict(color="lime", width=1, dash="dot"),
                        showlegend=False)
        fig.add_scatter(x=[df["Date"][p.breakout_idx], end_date],
                        y=[entry - atr, entry - atr], mode="lines",
                        line=dict(color="red", width=1, dash="dot"),
                        showlegend=False)

    wins = sum(1 for p in res.patterns if p.win is True)
    title = (f"{res.ticker} — {res.regime.upper()} market "
             f"({res.vol_regime}) · {len(res.patterns)} triangle"
             f"{'s' if len(res.patterns) != 1 else ''} · "
             f"{wins}/{len(res.patterns)} wins")

    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=50, b=20), height=420,
        xaxis=dict(type="date", rangebreaks=[dict(bounds=["sat", "mon"])]),
    )
    return fig


# ─────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────

def print_summary(results: List[TickerResult]):
    print("\n" + "=" * 78)
    print("ASCENDING TRIANGLE BACKTEST — PER TICKER")
    print("=" * 78)
    print(f"{'Ticker':<8}{'Market':<10}{'Vol':<12}{'Pats':>5}{'Wins':>6}"
          f"{'Win%':>7}{'AvgPnL(ATR)':>13}")
    print("-" * 78)

    for r in results:
        if r.error:
            print(f"{r.ticker:<8}{'—':<10}{'—':<12}{'—':>5}{'—':>6}{'—':>7}"
                  f"{'  ' + r.error:>13}")
            continue
        n = len(r.patterns)
        wins = sum(1 for p in r.patterns if p.win is True)
        wr = f"{100 * wins / n:.0f}%" if n else "—"
        avg = f"{np.mean([p.pnl_atr for p in r.patterns]):+.2f}" if n else "—"
        print(f"{r.ticker:<8}{r.regime:<10}{r.vol_regime:<12}{n:>5}{wins:>6}"
              f"{wr:>7}{avg:>13}")

    # aggregate by measured market regime
    print("\n" + "=" * 78)
    print("AGGREGATED BY MARKET TYPE")
    print("=" * 78)
    print(f"{'Market':<12}{'Tickers':>8}{'Pats':>6}{'Wins':>6}{'Win%':>7}"
          f"{'AvgPnL(ATR)':>13}{'Expectancy':>12}")
    print("-" * 78)

    for regime in ("bull", "bear", "sideways"):
        rs = [r for r in results if not r.error and r.regime == regime]
        all_p = [p for r in rs for p in r.patterns]
        n = len(all_p)
        if n == 0:
            print(f"{regime:<12}{len(rs):>8}{0:>6}{'—':>6}{'—':>7}{'—':>13}{'—':>12}")
            continue
        wins = sum(1 for p in all_p if p.win is True)
        avg = np.mean([p.pnl_atr for p in all_p])
        # expectancy in ATR per trade = win_rate*avg_win + loss_rate*avg_loss
        print(f"{regime:<12}{len(rs):>8}{n:>6}{wins:>6}"
              f"{100 * wins / n:>6.0f}%{avg:>+13.2f}{avg:>+12.2f}")

    total = [p for r in results if not r.error for p in r.patterns]
    if total:
        tw = sum(1 for p in total if p.win is True)
        print("-" * 78)
        print(f"{'ALL':<12}{'':<8}{len(total):>6}{tw:>6}"
              f"{100 * tw / len(total):>6.0f}%"
              f"{np.mean([p.pnl_atr for p in total]):>+13.2f}")
    print("=" * 78 + "\n")


def write_html(results: List[TickerResult], out_path: Path):
    """Write one HTML page with charts for tickers that HAD detections only."""
    detected = [r for r in results if not r.error and r.patterns]
    skipped = [r for r in results if not r.error and not r.patterns]

    parts = [
        "<html><head><meta charset='utf-8'>",
        "<title>Ascending Triangle Backtest</title>",
        "<style>body{background:#111;color:#eee;font-family:system-ui,"
        "sans-serif;margin:24px} h1{font-size:22px} h2{font-size:16px;"
        "color:#9ad} .skip{color:#888;font-size:13px;margin-top:30px} "
        ".chart{margin-bottom:36px;border-bottom:1px solid #333;padding-bottom:8px}"
        "</style></head><body>",
        "<h1>Ascending Triangle — Multi-Stock Backtest</h1>",
        f"<p>{len(detected)} of {len(detected) + len(skipped)} scanned tickers "
        "produced at least one detected pattern. Charts below show only those.</p>",
    ]

    include_js = True
    for r in detected:
        fig = build_figure(r)
        html = fig.to_html(full_html=False,
                           include_plotlyjs="cdn" if include_js else False)
        include_js = False
        parts.append(f"<div class='chart'>{html}</div>")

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
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS),
                    help="comma-separated tickers")
    ap.add_argument("--period", default="2y",
                    help="yfinance period (1y, 2y, 5y, max)")
    ap.add_argument("--no-open", action="store_true",
                    help="don't auto-open the HTML report")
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

    out = Path(__file__).resolve().parent / "ascending_triangle_report.html"
    write_html(results, out)
    print(f"Report written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
