"""
Rising Wedge — single-pattern backtest page
===========================================
    python -m patternscan.backtest_rising_wedge
"""

import argparse
import webbrowser
from pathlib import Path

from patternscan.rising_wedge import detect_rising_wedge
from patternscan._pattern_backtest import (
    DEFAULT_TICKERS, run_scan, write_report, line, markers)


def draw(fig, df, p):
    res, sup = p["lines"]["resistance"], p["lines"]["support"]
    meta = p["meta"]
    rx = list(range(res["start_idx"], res["end_idx"] + 1))
    line(fig, df, rx, [res["slope"] * x + res["intercept"] for x in rx], "red")
    sx = list(range(sup["start_idx"], sup["end_idx"] + 1))
    line(fig, df, sx, [sup["slope"] * x + sup["intercept"] for x in sx], "lime")
    markers(fig, df, [t["x"] for t in p["points"]["resistance_touches"]],
            [t["y"] for t in p["points"]["resistance_touches"]], "red", "triangle-down")
    markers(fig, df, [t["x"] for t in p["points"]["support_touches"]],
            [t["y"] for t in p["points"]["support_touches"]], "cyan", "triangle-up")
    fig.add_annotation(
        x=df["Date"][res["start_idx"]], y=res["slope"] * res["start_idx"] + res["intercept"],
        text=(f"R²(r/s)={meta['resistance_r2']:.2f}/{meta['support_r2']:.2f} · "
              f"conv={meta['convergence_ratio']:.2f}"),
        showarrow=False, yshift=16, font=dict(size=10, color="#9ad"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--period", default="2y")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    print(f"\nRising Wedge — scanning {len(tickers)} tickers over {args.period}...")
    hits, frames, regimes, errors = run_scan(
        tickers, args.period, lambda df: detect_rising_wedge(df)["patterns"],
        lambda p: p["points"]["breakdown"]["x"], "bear")
    print(f"\nTotal: {len(hits)} detections")

    out = Path(__file__).resolve().parent / "rising_wedge_report.html"
    write_report("Rising Wedge — Bearish",
                 "Two rising, converging lines (support steeper); breakdown below support.",
                 hits, frames, regimes, errors, out, draw,
                 lambda p: p["points"]["breakdown"]["x"], "bear")
    print(f"Report written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
