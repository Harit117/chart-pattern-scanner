"""
Double Bottom / Double Top — single-pattern backtest page
=========================================================
    python -m patternscan.backtest_double_top_bottom
"""

import argparse
import webbrowser
from pathlib import Path

from patternscan.double_top_bottom import detect_double
from patternscan._pattern_backtest import (
    DEFAULT_TICKERS, run_scan, write_report, line, markers)


def draw(fig, df, p):
    pts, neck, meta = p["points"], p["lines"]["neckline"], p["meta"]
    # the two equal extremes + the middle, connected (W or M silhouette)
    sx = [pts["p1"]["x"], pts["mid"]["x"], pts["p2"]["x"]]
    sy = [pts["p1"]["y"], pts["mid"]["y"], pts["p2"]["y"]]
    line(fig, df, sx, sy, "orange")
    markers(fig, df, sx, sy, "orange", "diamond", size=10)
    # neckline (horizontal at the middle level), extended to the breakout
    line(fig, df, [neck[0]["x"], neck[1]["x"]],
         [neck[0]["y"], neck[1]["y"]], "white", width=1.5, dash="dot")
    tag = "W" if p["direction"] == "bull" else "M"
    fig.add_annotation(
        x=df["Date"][pts["mid"]["x"]], y=pts["mid"]["y"],
        text=(f"{p['type'].replace('_', ' ')} ({tag}) · diff={meta['level_diff']:.0%} · "
              f"prom={meta['mid_prominence']:.0%} · move={meta['prior_move']:.0%}"),
        showarrow=False, yshift=18 if p["direction"] == "bull" else -18,
        font=dict(size=10, color="#9ad"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--period", default="2y")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    print(f"\nDouble Bottom/Top — scanning {len(tickers)} tickers over {args.period}...")
    hits, frames, regimes, errors = run_scan(
        tickers, args.period, lambda df: detect_double(df)["patterns"],
        lambda p: p["points"]["breakout"]["x"], lambda p: p["direction"])
    print(f"\nTotal: {len(hits)} detections")

    out = Path(__file__).resolve().parent / "double_top_bottom_report.html"
    write_report("Double Bottom / Double Top — Reversal",
                 "Two equal lows (W, bullish) or highs (M, bearish); neckline break confirms.",
                 hits, frames, regimes, errors, out, draw,
                 lambda p: p["points"]["breakout"]["x"], "both")
    print(f"Report written to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
