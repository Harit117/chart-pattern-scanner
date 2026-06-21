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
python -m patternscan.backtest_dashboard
python -m patternscan.backtest_dashboard --tickers NVDA,AAPL,TSLA --period 5y
```

Opens `pattern_dashboard.html` with a sidebar to filter by **stock**
(checkboxes + quick-select baskets) and by **pattern** (chart / candlestick
groups). Toggling a pattern shows/hides its overlays instantly across all
visible charts — no re-scan.

### Per-pattern report pages

Each pattern has a dedicated page with a backtest summary (TP +2 / SL −1 ATR,
15-bar horizon) and shape-quality readouts:

```bash
python -m patternscan.backtest_ascending_base
python -m patternscan.backtest_ascending_triangle
python -m patternscan.backtest_descending_triangle
python -m patternscan.backtest_symmetrical_triangle
python -m patternscan.backtest_falling_wedge
python -m patternscan.backtest_rising_wedge
python -m patternscan.backtest_inverse_hs
python -m patternscan.backtest_head_shoulders
python -m patternscan.backtest_cup_curved          # cup with handle
python -m patternscan.backtest_cup_no_handle        # cup without handle
python -m patternscan.backtest_double_top_bottom
```

Common flags: `--tickers AAA,BBB` · `--period 1y|2y|5y` · `--no-open`.

## Use a detector directly

```python
from patternscan.data_fetcher import fetch_stock_data
from patternscan.falling_wedge import detect_falling_wedge

df = fetch_stock_data("AAPL", "1d", "2y")
result = detect_falling_wedge(df)
print(result["detected"], len(result["patterns"]))
```

Every detector returns `{"detected": bool, "patterns": [...]}` where each
pattern carries its structural points, lines, and quality metadata.

## Project layout

```
patternscan/
  data_fetcher.py              # yfinance wrapper
  <pattern>_*.py / *.py        # one detector per pattern
  candlestick_patterns.py      # 15 candlestick detectors
  _pattern_backtest.py         # shared trade model + report builder
  backtest_*.py                # per-pattern report pages
  backtest_dashboard.py        # the interactive dashboard
```

## Notes

Data comes from Yahoo Finance via `yfinance`. This is a research/visualization
tool, **not** financial advice — backtest stats use a simple fixed ATR
TP/SL model and do not account for costs, slippage, or position sizing.

## License

MIT — see [LICENSE](LICENSE).
