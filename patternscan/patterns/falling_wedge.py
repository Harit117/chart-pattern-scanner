"""
Falling Wedge Pattern Detector (Detection Only)
================================================
Detects falling wedge patterns: two converging, downward-sloping
trendlines (resistance falling faster than support) followed by
an upward breakout.

Structural requirements:
  - At least 2 swing highs forming a declining resistance line
  - At least 2 swing lows forming a declining support line
  - Both slopes are negative (falling)
  - Resistance slope is steeper (more negative) than support slope
  - Lines converge (narrowing range)
  - Breakout above the resistance line
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional
import warnings

warnings.filterwarnings("ignore")


@dataclass
class FallingWedgeConfig:
    atr_period: int = 14
    swing_order: int = 3

    # Pattern geometry
    min_pattern_bars: int = 20
    max_pattern_bars: int = 120
    min_touches_resistance: int = 2
    min_touches_support: int = 2
    touch_tolerance_atr: float = 0.60   # how close a swing must be to the line

    # Slope constraints — both must be meaningfully negative
    max_support_slope_pct: float = -0.0001    # support must fall
    max_resistance_slope_pct: float = -0.0003 # resistance must fall steeper
    min_slope_diff_pct: float = 0.0002        # resistance must fall faster than support

    # Both boundaries must genuinely fall (kills flat-support "drift")
    min_resistance_total_decline: float = 0.03  # resistance drops ≥3% over span
    min_support_total_decline: float = 0.015    # support drops ≥1.5% over span

    # Taper, not a parallel channel: resistance must be clearly steeper
    min_steepness_ratio: float = 1.4        # |r_slope| ≥ 1.4 × |s_slope|

    # Convergence — the gap must narrow substantially
    min_convergence_ratio: float = 0.15    # end gap / start gap
    max_convergence_ratio: float = 0.50    # end gap ≤ 50% of start → must pinch in

    # Breakout
    breakout_search_bars: int = 20
    breakout_atr_buffer: float = 0.10

    # ── Shape-quality gates (reject things that aren't really wedges) ──
    min_line_r2: float = 0.50              # touches must lie on their lines
    max_envelope_violation_frac: float = 0.20  # ≤20% of bars may exit the wedge
    max_envelope_violation_depth_atr: float = 1.5  # deepest excursion, in ATR

    # Dedup
    min_gap_bars: int = 15


@dataclass
class FallingWedgePattern:
    start_idx: int
    end_idx: int
    breakout_idx: int

    resistance_slope: float
    resistance_intercept: float
    resistance_touches: List[int]

    support_slope: float
    support_intercept: float
    support_touches: List[int]

    convergence_ratio: float
    breakout_price: float
    pattern_bars: int

    resistance_r2: float = 0.0
    support_r2: float = 0.0
    envelope_violation_frac: float = 0.0

    @property
    def resistance_at(self):
        """Return resistance price at a given bar index."""
        def _at(idx):
            return self.resistance_slope * idx + self.resistance_intercept
        return _at

    @property
    def support_at(self):
        def _at(idx):
            return self.support_slope * idx + self.support_intercept
        return _at


def _compute_atr(df, period=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
                   axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def _swing_highs(prices, order):
    return [i for i in range(order, len(prices) - order)
            if all(prices[i] >= prices[i - j] for j in range(1, order + 1))
            and all(prices[i] >= prices[i + j] for j in range(1, order + 1))]


def _swing_lows(prices, order):
    return [i for i in range(order, len(prices) - order)
            if all(prices[i] <= prices[i - j] for j in range(1, order + 1))
            and all(prices[i] <= prices[i + j] for j in range(1, order + 1))]


def _fit_line(indices, prices):
    """Least-squares fit: returns (slope, intercept)."""
    x = np.array(indices, dtype=float)
    y = np.array(prices, dtype=float)
    if len(x) < 2:
        return 0.0, y[0] if len(y) else 0.0
    A = np.vstack([x, np.ones(len(x))]).T
    result = np.linalg.lstsq(A, y, rcond=None)
    return float(result[0][0]), float(result[0][1])


def _line_r2(indices, prices, slope, intercept):
    """Goodness of fit of touches to their line. 2 points → always 1.0."""
    x = np.array(indices, dtype=float)
    y = np.array(prices, dtype=float)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0


def _envelope_quality(high, low, atr, start, end,
                      r_slope, r_intercept, s_slope, s_intercept):
    """
    A real wedge contains price between its two lines. Measure how often /
    how far price escapes the envelope (High above resistance, Low below
    support), in ATR units.
    Returns (violation_frac, violation_depth).
    """
    xi = np.arange(start, end + 1)
    res_at = r_slope * xi + r_intercept
    sup_at = s_slope * xi + s_intercept
    hi = high[start:end + 1]
    lo = low[start:end + 1]
    atr_seg = atr.iloc[start:end + 1].to_numpy(dtype=float)
    atr_seg = np.where(atr_seg <= 0, np.nan, atr_seg)

    above = (hi - res_at) / atr_seg        # +ve = High pierced above resistance
    below = (sup_at - lo) / atr_seg        # +ve = Low pierced below support
    excursion = np.maximum(above, below)
    excursion = np.nan_to_num(excursion, nan=0.0)

    violation_frac = float(np.mean(excursion > 0.5)) if len(excursion) else 1.0
    violation_depth = float(np.max(excursion)) if len(excursion) else 0.0
    return violation_frac, violation_depth


def detect_falling_wedge(df: pd.DataFrame,
                         cfg: Optional[FallingWedgeConfig] = None) -> dict:
    if cfg is None:
        cfg = FallingWedgeConfig()

    n = len(df)
    if n < cfg.min_pattern_bars + cfg.atr_period:
        return {"detected": False, "patterns": []}

    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    close = df["Close"].values.astype(float)
    atr = _compute_atr(df, cfg.atr_period)

    sh = _swing_highs(high, cfg.swing_order)
    sl = _swing_lows(low, cfg.swing_order)

    if len(sh) < cfg.min_touches_resistance or \
       len(sl) < cfg.min_touches_support:
        return {"detected": False, "patterns": []}

    candidates = []

    # Try anchoring on pairs of swing highs for resistance
    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            r_start = sh[i]
            r_end = sh[j]
            span = r_end - r_start

            if span < cfg.min_pattern_bars or span > cfg.max_pattern_bars:
                continue

            # Gather all swing highs in this range
            r_touches = [s for s in sh if r_start <= s <= r_end]
            if len(r_touches) < cfg.min_touches_resistance:
                continue

            r_prices = [high[s] for s in r_touches]
            r_slope, r_intercept = _fit_line(r_touches, r_prices)

            # Resistance must be meaningfully falling
            ref_price = close[r_start]
            if ref_price <= 0:
                continue
            r_slope_norm = r_slope / ref_price
            if r_slope_norm > cfg.max_resistance_slope_pct:
                continue
            # Reject flat or rising resistance
            if r_slope >= 0:
                continue

            # Total decline of resistance line across span must be
            # meaningful, to avoid near-flat / shallow lines.
            r_start_price = r_slope * r_start + r_intercept
            r_end_price = r_slope * r_end + r_intercept
            if r_start_price > 0:
                r_total_decline = (r_start_price - r_end_price) / r_start_price
                if r_total_decline < cfg.min_resistance_total_decline:
                    continue

            # Verify touches are close to the fitted line
            cur_atr = atr.iloc[r_end]
            if cur_atr <= 0:
                continue
            tol = cfg.touch_tolerance_atr * cur_atr
            valid_r = [s for s in r_touches
                       if abs(high[s] - (r_slope * s + r_intercept)) <= tol]
            if len(valid_r) < cfg.min_touches_resistance:
                continue

            # Gather swing lows in the same range
            s_touches = [s for s in sl if r_start <= s <= r_end]
            if len(s_touches) < cfg.min_touches_support:
                continue

            s_prices = [low[s] for s in s_touches]
            s_slope, s_intercept = _fit_line(s_touches, s_prices)

            # Support must also be falling
            s_slope_norm = s_slope / ref_price
            if s_slope_norm > cfg.max_support_slope_pct:
                continue
            if s_slope >= 0:
                continue

            # Support must fall by a meaningful amount too — a near-flat
            # support line is a descending triangle / drift, not a wedge.
            s_start_price = s_slope * r_start + s_intercept
            s_end_price = s_slope * r_end + s_intercept
            if s_start_price > 0:
                s_total_decline = (s_start_price - s_end_price) / s_start_price
                if s_total_decline < cfg.min_support_total_decline:
                    continue

            # Resistance must fall faster than support → convergence
            slope_diff = s_slope - r_slope  # positive if resistance steeper
            if ref_price > 0 and slope_diff / ref_price < cfg.min_slope_diff_pct:
                continue

            # Taper check: resistance must be CLEARLY steeper than support,
            # otherwise the two lines are a parallel falling channel, not a
            # converging wedge.
            if abs(s_slope) > 1e-12:
                steepness_ratio = abs(r_slope) / abs(s_slope)
                if steepness_ratio < cfg.min_steepness_ratio:
                    continue

            # Convergence ratio
            gap_start = (r_slope * r_start + r_intercept) - \
                        (s_slope * r_start + s_intercept)
            gap_end = (r_slope * r_end + r_intercept) - \
                      (s_slope * r_end + s_intercept)
            if gap_start <= 0:
                continue
            conv = gap_end / gap_start
            if conv < cfg.min_convergence_ratio or \
               conv > cfg.max_convergence_ratio:
                continue

            # Verify support touches
            valid_s = [s for s in s_touches
                       if abs(low[s] - (s_slope * s + s_intercept)) <= tol]
            if len(valid_s) < cfg.min_touches_support:
                continue

            # ── Shape-quality gates ──────────────────────────
            # Touches must lie on their lines, and price must stay contained
            # within the wedge envelope (no repeated escapes through either side).
            r_r2 = _line_r2(valid_r, [high[s] for s in valid_r],
                            r_slope, r_intercept)
            s_r2 = _line_r2(valid_s, [low[s] for s in valid_s],
                            s_slope, s_intercept)
            if r_r2 < cfg.min_line_r2 or s_r2 < cfg.min_line_r2:
                continue

            env_frac, env_depth = _envelope_quality(
                high, low, atr, r_start, r_end,
                r_slope, r_intercept, s_slope, s_intercept)
            if env_frac > cfg.max_envelope_violation_frac:
                continue
            if env_depth > cfg.max_envelope_violation_depth_atr:
                continue

            # Breakout above resistance
            search_end = min(r_end + cfg.breakout_search_bars, n)
            bo_idx = None
            for b in range(r_end + 1, search_end):
                res_at_b = r_slope * b + r_intercept
                if close[b] > res_at_b + cfg.breakout_atr_buffer * cur_atr:
                    bo_idx = b
                    break
            if bo_idx is None:
                continue

            candidates.append(FallingWedgePattern(
                start_idx=r_start, end_idx=r_end, breakout_idx=bo_idx,
                resistance_slope=r_slope, resistance_intercept=r_intercept,
                resistance_touches=valid_r,
                support_slope=s_slope, support_intercept=s_intercept,
                support_touches=valid_s,
                convergence_ratio=float(conv),
                breakout_price=float(close[bo_idx]),
                pattern_bars=span,
                resistance_r2=float(r_r2), support_r2=float(s_r2),
                envelope_violation_frac=float(env_frac),
            ))

    # Deduplicate
    candidates.sort(key=lambda p: p.convergence_ratio)
    keep = []
    for c in candidates:
        if not any(abs(c.start_idx - k.start_idx) < cfg.min_gap_bars
                   for k in keep):
            keep.append(c)
    keep.sort(key=lambda p: p.start_idx)

    patterns_out = []
    for p in keep:
        patterns_out.append({
            "type": "falling_wedge",
            "points": {
                "resistance_touches": [{"x": s, "y": high[s]}
                                       for s in p.resistance_touches],
                "support_touches":    [{"x": s, "y": low[s]}
                                       for s in p.support_touches],
                "breakout": {"x": p.breakout_idx, "y": p.breakout_price},
            },
            "lines": {
                "resistance": {
                    "slope": p.resistance_slope,
                    "intercept": p.resistance_intercept,
                    "start_idx": p.start_idx,
                    "end_idx": p.breakout_idx,
                },
                "support": {
                    "slope": p.support_slope,
                    "intercept": p.support_intercept,
                    "start_idx": p.start_idx,
                    "end_idx": p.end_idx,
                },
            },
            "meta": {
                "convergence_ratio": round(p.convergence_ratio, 4),
                "pattern_bars": p.pattern_bars,
                "resistance_slope": round(p.resistance_slope, 6),
                "support_slope": round(p.support_slope, 6),
                "resistance_r2": round(p.resistance_r2, 3),
                "support_r2": round(p.support_r2, 3),
                "envelope_violation_frac": round(p.envelope_violation_frac, 3),
            },
        })

    return {"detected": len(patterns_out) > 0, "patterns": patterns_out}

# ── drawing + registration ──────────────────────────────────────────────
from patternscan._render import ln, mk, star
from patternscan.registry import Pattern, register


def _detect(df):
    return detect_falling_wedge(df)["patterns"]


def _draw(df, p):
    r, s = p["lines"]["resistance"], p["lines"]["support"]
    rx = list(range(r["start_idx"], r["end_idx"] + 1))
    sx = list(range(s["start_idx"], s["end_idx"] + 1))
    return [
        ln(rx, [r["slope"] * x + r["intercept"] for x in rx]),
        ln(sx, [s["slope"] * x + s["intercept"] for x in sx]),
        mk([t["x"] for t in p["points"]["resistance_touches"]],
           [t["y"] for t in p["points"]["resistance_touches"]], "triangle-down"),
        mk([t["x"] for t in p["points"]["support_touches"]],
           [t["y"] for t in p["points"]["support_touches"]], "triangle-up"),
        star(p["points"]["breakout"]["x"], p["points"]["breakout"]["y"]),
    ]


register(Pattern("falling_wedge", "Falling Wedge", "chart", "bull", "#ab47bc",
                 _detect, _draw, lambda p: p["points"]["breakout"]["x"]))
