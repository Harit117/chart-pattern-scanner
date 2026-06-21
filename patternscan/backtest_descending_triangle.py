"""
Descending Triangle — single-pattern backtest page
==================================================
    python -m patternscan.backtest_descending_triangle
"""

import argparse
import webbrowser
from pathlib import Path

from patternscan.descending_triangle_detector import detect_descending_triangle
from patternscan._pattern_backtest import (
    DEFAULT_TICKERS, run_scan, write_report, line, markers)


def draw(fig, df, p):
    sup, res = p["lines"]["support"], p["lines"]["resistance"]
    meta = p["meta"]
    # flat support (red), falling resistance (lime)
    line(fig, df, [sup["start_idx"], sup["end_idx"]],
         [sup["intercept"], sup["intercept"]], "red")
    rx = list(range(res["start_idx"], res["end_idx"] + 1))
    line(fig, df, rx, [res["slope"] * x + res["intercept"] for x in rx], "lime")
    markers(fig, df, [t["x"] for t in p["points"]["support_touches"]],
            [t["y"] for t in p["points"]["support_touches"]], "cyan", "triangle-up")
    markers(fig, df, [t["x"] for t in p["points"]["resistance_touches"]],
            [t["y"] for t in p["points"]["resistance_touches"]], "red", "triangle-down")
    fig.add_annotation(
        x=df["Date"][res["start_idx"]], y=res["slope"] * res["start_idx"] + res["intercept"],
        text=(f"R²={meta['resistance_r2']:.2f} · conv={meta['convergence_ratio']:.2f} · "
              f"fall={meta['fall_ratio']:.0%}"),
        showarrow=False, yshift=14, font=dict(size=10, color="#9ad"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--period", default="2y")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    print(f"\nDescending Triangle — scanning {len(tickers)} tickers over {args.period}...")
    hits, frames, regimes, errors = run_scan(
        tickers, args.period, lambda df: detect_descending_triangle(df)["patterns"],
        lambda p: p["points"]["breakdown"]["x"], "bear")
    print(f"\nTotal: {len(hits)} detections")

    out = Path(__file__).resolve().parent / "descending_triangle_report.html"
    write_report("Descending Triangle — Bearish",
                 "Flat support + falling resistance, breakdown below support.",
                 hits, frames, regimes, errors, out, draw,
                 lambda p: p["points"]["breakdown"]["x"], "bear")
    print(f"Report written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
