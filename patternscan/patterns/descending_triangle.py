"""
Descending Triangle Detector (Detection Only)
=============================================
Mirror of the ascending triangle: a FLAT support (horizontal lows) with a
FALLING resistance (lower highs) converging onto it, resolving in a bearish
breakdown below the support.

  - ≥2 swing lows clustered at a similar level  -> flat support
  - ≥2 swing highs stepping DOWN                 -> falling resistance (neg slope)
  - lines converge (gap narrows toward the apex)
  - resistance fit is clean (R²), price stays contained
  - breakdown: close below support
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional
import warnings

warnings.filterwarnings("ignore")


@dataclass
class DescTriangleConfig:
    atr_period: int = 14
    swing_order: int = 3
    min_touches_support: int = 2
    min_lower_highs: int = 2
    support_tolerance_atr: float = 0.45        # how tight the flat support cluster is
    descending_pct: float = 0.50               # share of highs that step down
    min_triangle_bars: int = 12
    max_triangle_bars: int = 120
    min_slope_per_bar: float = 0.0004          # resistance must fall meaningfully
    max_slope_per_bar: float = 0.05
    min_resistance_total_decline: float = 0.05  # resistance drops ≥5% over the span
    min_convergence_ratio: float = 0.10
    max_convergence_ratio: float = 0.85
    min_resistance_r2: float = 0.50
    max_resistance_violation_frac: float = 0.20
    min_fall_ratio: float = 0.30               # resistance must close ≥30% of gap
    breakout_atr_buffer: float = 0.10
    breakout_search_bars: int = 25
    min_gap_bars: int = 12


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
    if len(x) < 2:
        return 0.0, float(y[0]) if len(y) else 0.0, 1.0
    A = np.vstack([x, np.ones(len(x))]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return float(slope), float(intercept), float(r2)


def detect_descending_triangle(df: pd.DataFrame,
                               cfg: Optional[DescTriangleConfig] = None) -> dict:
    if cfg is None:
        cfg = DescTriangleConfig()
    n = len(df)
    if n < cfg.min_triangle_bars + cfg.atr_period:
        return {"detected": False, "patterns": []}

    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    close = df["Close"].values.astype(float)
    atr = _atr(df, cfg.atr_period)

    sh = _swing_highs(high, cfg.swing_order)
    sl = _swing_lows(low, cfg.swing_order)
    if len(sl) < cfg.min_touches_support or len(sh) < cfg.min_lower_highs:
        return {"detected": False, "patterns": []}

    low_prices = np.array([low[i] for i in sl])
    candidates = []

    for a, anchor in enumerate(sl):
        anchor_atr = atr.iloc[anchor]
        if anchor_atr <= 0:
            continue
        tol = cfg.support_tolerance_atr * anchor_atr
        cluster = [sl[j] for j in range(len(sl)) if abs(low_prices[j] - low_prices[a]) <= tol]
        if len(cluster) < cfg.min_touches_support:
            continue

        support_level = float(np.mean([low[i] for i in cluster]))
        first, last = min(cluster), max(cluster)
        span = last - first
        if span < cfg.min_triangle_bars or span > cfg.max_triangle_bars:
            continue

        highs_in = [i for i in sh if first <= i <= last]
        if len(highs_in) < cfg.min_lower_highs:
            continue

        hp = [high[i] for i in highs_in]
        if len(hp) >= 2:
            pairs = list(zip(hp[:-1], hp[1:]))
            desc = sum(1 for x, y in pairs if y < x) / len(pairs)
            if desc < cfg.descending_pct:
                continue

        r_slope, r_int, r_r2 = _fit(highs_in, hp)
        ref = close[last]
        if ref <= 0:
            continue
        slope_norm = -r_slope / ref            # falling -> positive
        if slope_norm < cfg.min_slope_per_bar or slope_norm > cfg.max_slope_per_bar:
            continue
        if r_r2 < cfg.min_resistance_r2:
            continue
        # resistance must fall by a meaningful total amount (not near-flat)
        r0p, r1p = r_slope * first + r_int, r_slope * last + r_int
        if r0p <= 0 or (r0p - r1p) / r0p < cfg.min_resistance_total_decline:
            continue

        # Convergence: gap from resistance to flat support narrows
        gap0 = (r_slope * first + r_int) - support_level
        gap1 = (r_slope * last + r_int) - support_level
        if gap0 <= 0:
            continue
        conv = gap1 / gap0
        if conv < cfg.min_convergence_ratio or conv > cfg.max_convergence_ratio:
            continue
        fall_ratio = (gap0 - gap1) / gap0
        if fall_ratio < cfg.min_fall_ratio:
            continue

        # Resistance containment — highs shouldn't poke far above the line
        xi = np.arange(first, last + 1)
        res_at = r_slope * xi + r_int
        seg_high = high[first:last + 1]
        seg_atr = atr.iloc[first:last + 1].to_numpy(float)
        seg_atr = np.where(seg_atr <= 0, np.nan, seg_atr)
        pierce = np.nan_to_num((seg_high - res_at) / seg_atr, nan=0.0)
        if (np.mean(pierce > 0.5) if len(pierce) else 1.0) > cfg.max_resistance_violation_frac:
            continue

        # Breakdown below support
        thr = support_level - cfg.breakout_atr_buffer * atr.iloc[last]
        bo = None
        for b in range(last + 1, min(last + cfg.breakout_search_bars, n)):
            if close[b] < thr:
                bo = b
                break
        if bo is None:
            continue

        candidates.append({
            "type": "descending_triangle",
            "_first": first, "_last": last, "_r2": r_r2,
            "points": {
                "breakdown": {"x": bo, "y": float(close[bo])},
                "support_touches": [{"x": i, "y": float(low[i])} for i in cluster],
                "resistance_touches": [{"x": i, "y": float(high[i])} for i in highs_in],
            },
            "lines": {
                "support": {"slope": 0.0, "intercept": support_level,
                            "start_idx": first, "end_idx": bo},
                "resistance": {"slope": r_slope, "intercept": r_int,
                               "start_idx": first, "end_idx": last},
            },
            "meta": {
                "support_level": round(support_level, 4),
                "resistance_r2": round(r_r2, 3),
                "convergence_ratio": round(conv, 3),
                "fall_ratio": round(fall_ratio, 3),
                "pattern_bars": span,
            },
        })

    # Dedup by overlap, keep best resistance fit
    candidates.sort(key=lambda c: c["_r2"], reverse=True)
    keep = []
    for c in candidates:
        if not any(c["_first"] <= k["_last"] and k["_first"] <= c["_last"] for k in keep):
            keep.append(c)
    keep.sort(key=lambda c: c["_first"])
    for c in keep:
        del c["_first"], c["_last"], c["_r2"]
    return {"detected": len(keep) > 0, "patterns": keep}


# ── drawing + registration ──────────────────────────────────────────────
from patternscan._render import ln, mk, star
from patternscan.registry import Pattern, register


def _detect(df):
    return detect_descending_triangle(df)["patterns"]


def _draw(df, p):
    sup, res = p["lines"]["support"], p["lines"]["resistance"]
    rx = list(range(res["start_idx"], res["end_idx"] + 1))
    return [
        ln([sup["start_idx"], sup["end_idx"]], [sup["intercept"], sup["intercept"]]),
        ln(rx, [res["slope"] * x + res["intercept"] for x in rx]),
        mk([t["x"] for t in p["points"]["support_touches"]],
           [t["y"] for t in p["points"]["support_touches"]], "triangle-up"),
        mk([t["x"] for t in p["points"]["resistance_touches"]],
           [t["y"] for t in p["points"]["resistance_touches"]], "triangle-down"),
        star(p["points"]["breakdown"]["x"], p["points"]["breakdown"]["y"]),
    ]


register(Pattern("descending_triangle", "Descending Triangle", "chart", "bear",
                 "#ffa726", _detect, _draw, lambda p: p["points"]["breakdown"]["x"]))
