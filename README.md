# Chart Pattern Scanner

Detects classic **chart patterns** and **candlestick patterns** in stock price
data and renders them as interactive Plotly charts — either as an all-in-one
filterable dashboard or as focused per-pattern report pages.

Each detector is geometry-first: patterns are validated against real structural
rules (line fits / R², convergence, symmetry, prior-trend context, breakout
confirmation) rather than loose heuristics, so what gets drawn is what was
actually validated.

## Patterns

**Chart patterns (11)**

| Pattern | Type | What it looks for |
|---|---|---|
| Ascending Base | bullish | Rising swing-low pullbacks (drawn as arcs) under a flat ceiling |
| Ascending Triangle | bullish | Flat resistance + rising support |
| Descending Triangle | bearish | Flat support + falling resistance |
| Symmetrical Triangle | both | Falling resistance + rising support converging to an apex |
| Falling Wedge | bullish | Two falling, converging lines; breakout up |
| Rising Wedge | bearish | Two rising, converging lines; breakdown |
| Inverse Head & Shoulders | bullish | Three troughs (head lowest) + horizontal neckline, after a downtrend |
| Head & Shoulders | bearish | Three peaks (head highest) + horizontal neckline, after an uptrend |
| Cup With Handle | bullish | Curvature-fit bowl + shallow handle |
| Cup Without Handle | bullish | Curvature-fit bowl, breakout off the rim |
| Double Bottom / Top | both | Two equal lows (W) or highs (M) + neckline break |

**Candlestick patterns (15):** Doji, Hammer, Inverted Hammer, Shooting Star,
Hanging Man, Bullish/Bearish Engulfing, Morning/Evening Star, Three White
Soldiers, Three Black Crows, Piercing Line, Dark Cloud Cover, Bullish/Bearish
Harami.

## Install

```bash
git clone https://github.com/<your-username>/chart-pattern-scanner.git
cd chart-pattern-scanner
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.9+.

## Usage

### Interactive dashboard (all patterns, filterable)

```bash
python -m patternscan.dashboard
python -m patternscan.dashboard --tickers NVDA,AAPL,TSLA --period 5y
```

Opens `pattern_dashboard.html` with a sidebar to filter by **stock**
(checkboxes + quick-select baskets) and by **pattern** (chart / candlestick
groups). Toggling a pattern shows/hides its overlays instantly across all
visible charts — no re-scan.

### Per-pattern report pages

`report.py` generates a focused backtest page for one chart pattern (or every
chart pattern), with a trade summary (TP +2 / SL −1 ATR, 15-bar horizon):

```bash
python -m patternscan.report --list                 # list pattern keys
python -m patternscan.report --pattern falling_wedge
python -m patternscan.report                         # all chart patterns
```

Common flags: `--tickers AAA,BBB` · `--period 1y|2y|5y` · `--no-open`.

## Architecture

Each chart pattern is a self-contained module in `patternscan/patterns/` that
**registers itself** with the central registry, exposing a uniform interface:

```python
detect(df)          -> list of detected patterns
draw(df, pattern)   -> shapes to plot for that pattern
entry_idx(pattern)  -> the breakout/breakdown bar
```

The dashboard and report pages just loop over `registry.all_patterns()` —
**adding a new pattern is one new file** under `patterns/` that calls
`register(...)`; nothing else needs editing.

### Use a detector directly

```python
from patternscan.data_fetcher import fetch_stock_data
from patternscan.patterns.falling_wedge import detect_falling_wedge

df = fetch_stock_data("AAPL", "1d", "2y")
result = detect_falling_wedge(df)
print(result["detected"], len(result["patterns"]))
```

Or via the registry:

```python
from patternscan import registry
pat = registry.get("falling_wedge")
patterns = pat.detect(df)
```

Every detector returns `{"detected": bool, "patterns": [...]}` where each
pattern carries its structural points, lines, and quality metadata.

## Project layout

```
patternscan/
  registry.py                  # central pattern registry
  _render.py                   # shape helpers + Plotly renderer
  data_fetcher.py              # yfinance wrapper
  patterns/                    # one self-registering file per chart pattern
    ascending_base.py
    falling_wedge.py
    ... (11 chart patterns)
  candlestick_patterns.py      # 15 candlestick detectors
  candlesticks.py              # registers the candlesticks
  _pattern_backtest.py         # shared trade model + report builder
  report.py                    # per-pattern report pages
  dashboard.py                 # the interactive dashboard
```

## Notes

Data comes from Yahoo Finance via `yfinance`. This is a research/visualization
tool, **not** financial advice — backtest stats use a simple fixed ATR
TP/SL model and do not account for costs, slippage, or position sizing.

## License

MIT — see [LICENSE](LICENSE).
