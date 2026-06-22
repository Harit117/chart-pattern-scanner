"""
Per-pattern report page (registry-driven)
==========================================
Generates a focused backtest report page for one chart pattern (or every chart
pattern). Each detection is drawn via the pattern's own ``draw`` and the trade
is simulated with the shared ATR model (TP 2 / SL 1 ATR, 15-bar horizon).

    python -m patternscan.report --pattern falling_wedge
    python -m patternscan.report                      # all chart patterns
    python -m patternscan.report --list               # list pattern keys
"""

import argparse
import webbrowser
from pathlib import Path

from patternscan import registry
from patternscan._render import render
from patternscan._pattern_backtest import DEFAULT_TICKERS, run_scan, write_report


def build(pat, tickers, period, no_open):
    draw_fn = lambda fig, df, pattern: render(fig, df, pat.draw(df, pattern), pat.color)
    if pat.direction == "both":
        direction = lambda p: (p.get("direction", "bull") if isinstance(p, dict) else "bull")
    else:
        direction = pat.direction

    print(f"\n{pat.name} — scanning {len(tickers)} tickers over {period}...")
    hits, frames, regimes, errors = run_scan(
        tickers, period, pat.detect, pat.entry_idx, direction)
    print(f"Total: {len(hits)} detections")

    out = Path(__file__).resolve().parent / f"{pat.key}_report.html"
    write_report(pat.name, f"{pat.direction.upper()} pattern.",
                 hits, frames, regimes, errors, out, draw_fn,
                 pat.entry_idx, pat.direction if pat.direction != "both" else "both")
    print(f"Report written to: {out}")
    if not no_open:
        webbrowser.open(out.as_uri())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", help="pattern key (default: all chart patterns)")
    ap.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    ap.add_argument("--period", default="2y")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--list", action="store_true", help="list available pattern keys")
    args = ap.parse_args()

    if args.list:
        for p in registry.chart_patterns():
            print(f"  {p.key:<22} {p.name}")
        return

    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if args.pattern:
        build(registry.get(args.pattern), tickers, args.period, args.no_open)
    else:
        for p in registry.chart_patterns():
            build(p, tickers, args.period, no_open=True)


if __name__ == "__main__":
    main()
