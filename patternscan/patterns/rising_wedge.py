"""
Rising Wedge Detector (Detection Only)
======================================
Mirror of the falling wedge: two RISING, converging trendlines (support rising
FASTER than resistance) that resolve in a bearish breakdown below support.

Structural requirements:
  - ≥2 swing highs forming a rising resistance line
  - ≥2 swing lows forming a rising support line
  - both slopes positive (rising)
  - support slope steeper than resistance slope  -> converging (taper)
  - gap narrows substantially (convergence)
  - breakdown below the support line
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional
import warnings

warnings.filterwarnings("ignore")


@dataclass
class RisingWedgeConfig:
    atr_period: int = 14
    swing_order: int = 3
    min_pattern_bars: int = 20
    max_pattern_bars: int = 120
    min_touches: int = 2
    touch_tolerance_atr: float = 0.60

    min_support_slope_pct: float = 0.0006       # support must rise steeper
    min_resistance_slope_pct: float = 0.0004    # resistance must clearly rise too
    min_slope_diff_pct: float = 0.0002          # support faster than resistance
    min_support_total_rise: float = 0.06
    min_resistance_total_rise: float = 0.04     # upper line not near-flat
    min_steepness_ratio: float = 1.4            # |s_slope| ≥ 1.4 × |r_slope|

    min_convergence_ratio: float = 0.15
    max_convergence_ratio: float = 0.50

    breakout_search_bars: int = 20
    breakout_atr_buffer: float = 0.10

    min_line_r2: float = 0.50
    max_envelope_violation_frac: float = 0.20
    max_envelope_violation_depth_atr: float = 1.5
    min_gap_bars: int = 15


def _atr(df, period=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
                   axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def _swing_highs(p, order):
    return [i for i in range(order, len(p) - order)
            if all(p[i] >= p[i - j] for j in range(1, order + 1))
            and all(p[i] >= p[i + j] for j in range(1, order + 1))]


def _swing_lows(p, order):
    return [i for i in range(order, len(p) - order)
            if all(p[i] <= p[i - j] for j in range(1, order + 1))
            and all(p[i] <= p[i + j] for j in range(1, order + 1))]


def _fit(idx, y):
    x = np.array(idx, float)
    y = np.array(y, float)
    A = np.vstack([x, np.ones(len(x))]).T
    return [float(v) for v in np.linalg.lstsq(A, y, rcond=None)[0]]


def _r2(idx, y, slope, intercept):
    x = np.array(idx, float)
    y = np.array(y, float)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0


def detect_rising_wedge(df: pd.DataFrame,
                        cfg: Optional[RisingWedgeConfig] = None) -> dict:
    if cfg is None:
        cfg = RisingWedgeConfig()
    n = len(df)
    if n < cfg.min_pattern_bars + cfg.atr_period:
        return {"detected": False, "patterns": []}

    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    close = df["Close"].values.astype(float)
    atr = _atr(df, cfg.atr_period)

    sh = _swing_highs(high, cfg.swing_order)
    sl = _swing_lows(low, cfg.swing_order)
    if len(sh) < cfg.min_touches or len(sl) < cfg.min_touches:
        return {"detected": False, "patterns": []}

    candidates = []
    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            r_start, r_end = sh[i], sh[j]
            span = r_end - r_start
            if span < cfg.min_pattern_bars or span > cfg.max_pattern_bars:
                continue
            r_touch = [s for s in sh if r_start <= s <= r_end]
            if len(r_touch) < cfg.min_touches:
                continue
            r_slope, r_int = _fit(r_touch, [high[s] for s in r_touch])
            if r_slope <= 0:                       # resistance must rise
                continue
            ref = close[r_start]
            if ref <= 0 or r_slope / ref < cfg.min_resistance_slope_pct:
                continue
            r0, r1 = r_slope * r_start + r_int, r_slope * r_end + r_int
            if r0 <= 0 or (r1 - r0) / r0 < cfg.min_resistance_total_rise:
                continue

            cur_atr = atr.iloc[r_end]
            if cur_atr <= 0:
                continue
            tol = cfg.touch_tolerance_atr * cur_atr
            valid_r = [s for s in r_touch if abs(high[s] - (r_slope * s + r_int)) <= tol]
            if len(valid_r) < cfg.min_touches:
                continue

            s_touch = [s for s in sl if r_start <= s <= r_end]
            if len(s_touch) < cfg.min_touches:
                continue
            s_slope, s_int = _fit(s_touch, [low[s] for s in s_touch])
            if s_slope <= 0:                       # support must rise
                continue
            if s_slope / ref < cfg.min_support_slope_pct:
                continue
            s0, s1 = s_slope * r_start + s_int, s_slope * r_end + s_int
            if s0 <= 0 or (s1 - s0) / s0 < cfg.min_support_total_rise:
                continue

            # support must rise faster than resistance -> converging
            if (s_slope - r_slope) / ref < cfg.min_slope_diff_pct:
                continue
            if abs(r_slope) > 1e-12 and abs(s_slope) / abs(r_slope) < cfg.min_steepness_ratio:
                continue

            gap0 = (r_slope * r_start + r_int) - (s_slope * r_start + s_int)
            gap1 = (r_slope * r_end + r_int) - (s_slope * r_end + s_int)
            if gap0 <= 0:
                continue
            conv = gap1 / gap0
            if conv < cfg.min_convergence_ratio or conv > cfg.max_convergence_ratio:
                continue

            valid_s = [s for s in s_touch if abs(low[s] - (s_slope * s + s_int)) <= tol]
            if len(valid_s) < cfg.min_touches:
                continue
            r_r2 = _r2(valid_r, [high[s] for s in valid_r], r_slope, r_int)
            s_r2 = _r2(valid_s, [low[s] for s in valid_s], s_slope, s_int)
            if r_r2 < cfg.min_line_r2 or s_r2 < cfg.min_line_r2:
                continue

            # envelope containment
            xi = np.arange(r_start, r_end + 1)
            res_at, sup_at = r_slope * xi + r_int, s_slope * xi + s_int
            hi, lo = high[r_start:r_end + 1], low[r_start:r_end + 1]
            seg_atr = atr.iloc[r_start:r_end + 1].to_numpy(float)
            seg_atr = np.where(seg_atr <= 0, np.nan, seg_atr)
            exc = np.maximum((hi - res_at) / seg_atr, (sup_at - lo) / seg_atr)
            exc = np.nan_to_num(exc, nan=0.0)
            if (np.mean(exc > 0.5) if len(exc) else 1.0) > cfg.max_envelope_violation_frac:
                continue
            if (np.max(exc) if len(exc) else 0.0) > cfg.max_envelope_violation_depth_atr:
                continue

            # breakdown below support
            bo = None
            for b in range(r_end + 1, min(r_end + cfg.breakout_search_bars, n)):
                if close[b] < (s_slope * b + s_int) - cfg.breakout_atr_buffer * cur_atr:
                    bo = b
                    break
            if bo is None:
                continue

            candidates.append({
                "type": "rising_wedge",
                "_first": r_start, "_last": r_end, "_conv": conv,
                "points": {
                    "breakdown": {"x": bo, "y": float(close[bo])},
                    "resistance_touches": [{"x": s, "y": float(high[s])} for s in valid_r],
                    "support_touches": [{"x": s, "y": float(low[s])} for s in valid_s],
                },
                "lines": {
                    "resistance": {"slope": r_slope, "intercept": r_int,
                                   "start_idx": r_start, "end_idx": bo},
                    "support": {"slope": s_slope, "intercept": s_int,
                                "start_idx": r_start, "end_idx": r_end},
                },
                "meta": {
                    "convergence_ratio": round(conv, 3),
                    "resistance_r2": round(r_r2, 3),
                    "support_r2": round(s_r2, 3),
                    "pattern_bars": span,
                },
            })

    candidates.sort(key=lambda c: c["_conv"])     # tighter pinch first
    keep = []
    for c in candidates:
        if not any(abs(c["_first"] - k["_first"]) < cfg.min_gap_bars for k in keep):
            keep.append(c)
    keep.sort(key=lambda c: c["_first"])
    for c in keep:
        del c["_first"], c["_last"], c["_conv"]
    return {"detected": len(keep) > 0, "patterns": keep}


# ── drawing + registration ──────────────────────────────────────────────
from patternscan._render import ln, mk, star
from patternscan.registry import Pattern, register


def _detect(df):
    return detect_rising_wedge(df)["patterns"]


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
        star(p["points"]["breakdown"]["x"], p["points"]["breakdown"]["y"]),
    ]


register(Pattern("rising_wedge", "Rising Wedge", "chart", "bear", "#ef5350",
                 _detect, _draw, lambda p: p["points"]["breakdown"]["x"]))
