"""
Cup Without Handle — Curvature-First Detector
=============================================
Same philosophy as cup_handle_curved.py, but with NO handle: the cup itself
is the whole pattern and the breakout is taken straight off the right rim.

  1. Between two rim candidates, fit a parabola  y = A·t² + B·t + C  to price
     (t normalised to [0, 1] across the span).
  2. Accept only if that parabola is a real upward bowl: A > 0, high R², and
     its vertex (the mathematical cup low) sits near the middle.
  3. The cup low is the PARABOLA VERTEX, not a swing point.
  4. Breakout above the rim confirms it (no handle pullback required).

The validated parabola is returned as sampled points ("curve") so the plot
draws the literal detected curve. Output schema mirrors cup_handle_curved.py
minus the handle fields.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional

import warnings
warnings.filterwarnings("ignore")

from patternscan.patterns.cup_with_handle import _compute_atr, _swing_highs, _fit_bowl


@dataclass
class CurvedCupNHConfig:
    atr_period: int = 14
    swing_order: int = 5

    # Cup span
    min_cup_bars: int = 25
    max_cup_bars: int = 150

    # Curve / bowl quality
    min_curve_r2: float = 0.70           # price must follow the parabola
    min_curvature: float = 0.15          # A on the depth-normalised fit
    vertex_center_tol: float = 0.18      # vertex must sit in 0.5 ± tol of the span

    # Cup geometry
    min_cup_depth_pct: float = 0.08
    max_cup_depth_pct: float = 0.40
    rim_tolerance_pct: float = 0.06      # right rim within X% of left rim
    max_rim_violation_frac: float = 0.08 # price rarely breaches the rim mid-cup

    # Breakout (straight off the right rim — no handle)
    breakout_search_bars: int = 25
    breakout_atr_buffer: float = 0.10

    # Prior uptrend
    trend_lookback: int = 50
    min_trend_gain_pct: float = 0.05

    # Dedup
    min_gap_bars: int = 20


@dataclass
class CurvedCupNH:
    left_rim_idx: int
    cup_low_idx: int
    right_rim_idx: int
    breakout_idx: int

    left_rim_price: float
    cup_low_price: float
    right_rim_price: float
    breakout_price: float

    cup_depth_pct: float
    curve_r2: float
    curvature: float
    vertex_pos: float
    symmetry: float
    pattern_bars: int

    curve_x: List[int]
    curve_y: List[float]


def detect_curved_cup_without_handle(df: pd.DataFrame,
                                     cfg: Optional[CurvedCupNHConfig] = None) -> dict:
    if cfg is None:
        cfg = CurvedCupNHConfig()

    n = len(df)
    if n < cfg.min_cup_bars + cfg.atr_period:
        return {"detected": False, "patterns": []}

    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    close = df["Close"].values.astype(float)
    atr = _compute_atr(df, cfg.atr_period)

    sh = _swing_highs(high, cfg.swing_order)
    if len(sh) < 2:
        return {"detected": False, "patterns": []}

    candidates: List[CurvedCupNH] = []

    for i in range(len(sh)):
        for j in range(i + 1, len(sh)):
            lr, rr = sh[i], sh[j]
            span = rr - lr
            if span < cfg.min_cup_bars or span > cfg.max_cup_bars:
                continue

            lr_p, rr_p = high[lr], high[rr]
            if lr_p == 0:
                continue
            if abs(rr_p - lr_p) / lr_p > cfg.rim_tolerance_pct:
                continue

            # ── Fit the bowl to the price between the rims ──
            seg = close[lr:rr + 1]
            A, B, C, r2, vt, curve_real = _fit_bowl(seg)

            if A <= cfg.min_curvature:
                continue
            if r2 < cfg.min_curve_r2:
                continue
            if not (0.5 - cfg.vertex_center_tol <= vt <= 0.5 + cfg.vertex_center_tol):
                continue

            # Cup low = the parabola vertex (mapped back to a bar)
            cl_idx = lr + int(round(vt * span))
            cl_idx = max(lr + 1, min(rr - 1, cl_idx))
            vy = float(curve_real[int(round(vt * span))]
                       if 0 <= round(vt * span) < len(curve_real) else low[cl_idx])

            rim_level = max(lr_p, rr_p)
            depth = (rim_level - vy) / rim_level
            if depth < cfg.min_cup_depth_pct or depth > cfg.max_cup_depth_pct:
                continue

            # Rim containment — price shouldn't poke above the rim inside the cup
            seg_high = high[lr:rr + 1]
            seg_atr = atr.iloc[lr:rr + 1].to_numpy(dtype=float)
            seg_atr = np.where(seg_atr <= 0, np.nan, seg_atr)
            pierce = np.nan_to_num((seg_high - rim_level) / seg_atr, nan=0.0)
            if (np.mean(pierce > 0.3) if len(pierce) else 1.0) > cfg.max_rim_violation_frac:
                continue

            # Symmetry of the two arms
            left_dur, right_dur = cl_idx - lr, rr - cl_idx
            hi_dur = max(left_dur, right_dur)
            symmetry = min(left_dur, right_dur) / hi_dur if hi_dur > 0 else 0.0

            # Prior uptrend
            ts = max(0, lr - cfg.trend_lookback)
            if lr - ts < 10 or close[ts] == 0:
                continue
            if (close[lr] - close[ts]) / close[ts] < cfg.min_trend_gain_pct:
                continue

            # ── Breakout above the rim, straight off the right rim ──
            bo_th = rim_level + cfg.breakout_atr_buffer * atr.iloc[rr]
            b_end = min(rr + cfg.breakout_search_bars, n)
            bo_idx = None
            for b in range(rr + 1, b_end):
                if close[b] > bo_th:
                    bo_idx = b
                    break
            if bo_idx is None:
                continue

            candidates.append(CurvedCupNH(
                left_rim_idx=lr, cup_low_idx=cl_idx, right_rim_idx=rr,
                breakout_idx=bo_idx,
                left_rim_price=float(lr_p), cup_low_price=float(vy),
                right_rim_price=float(rr_p), breakout_price=float(close[bo_idx]),
                cup_depth_pct=float(depth), curve_r2=float(r2),
                curvature=float(A), vertex_pos=float(vt),
                symmetry=float(symmetry), pattern_bars=bo_idx - lr,
                curve_x=list(range(lr, rr + 1)),
                curve_y=[float(v) for v in curve_real],
            ))

    # Dedup — keep the best-fitting bowl per region
    candidates.sort(key=lambda p: p.curve_r2, reverse=True)
    keep: List[CurvedCupNH] = []
    for c in candidates:
        if not any(abs(c.cup_low_idx - k.cup_low_idx) < cfg.min_gap_bars for k in keep):
            keep.append(c)
    keep.sort(key=lambda p: p.left_rim_idx)

    out = []
    for p in keep:
        out.append({
            "type": "cup_without_handle_curved",
            "points": {
                "left_rim":  {"x": p.left_rim_idx,  "y": p.left_rim_price},
                "cup_low":   {"x": p.cup_low_idx,    "y": p.cup_low_price},
                "right_rim": {"x": p.right_rim_idx,   "y": p.right_rim_price},
                "breakout":  {"x": p.breakout_idx,     "y": p.breakout_price},
            },
            "curve": {"x": p.curve_x, "y": p.curve_y},
            "meta": {
                "cup_depth_pct": round(p.cup_depth_pct, 4),
                "curve_r2": round(p.curve_r2, 3),
                "curvature": round(p.curvature, 3),
                "vertex_pos": round(p.vertex_pos, 3),
                "symmetry": round(p.symmetry, 3),
                "pattern_bars": p.pattern_bars,
            },
        })

    return {"detected": len(out) > 0, "patterns": out}


# ── drawing + registration ──────────────────────────────────────────────
from patternscan._render import ln, mk, star
from patternscan.registry import Pattern, register


def _detect(df):
    return detect_curved_cup_without_handle(df)["patterns"]


def _draw(df, p):
    pts, curve = p["points"], p["curve"]
    rim_y = max(pts["left_rim"]["y"], pts["right_rim"]["y"])
    keys = ["left_rim", "cup_low", "right_rim"]
    return [
        ln(curve["x"], curve["y"]),
        ln([pts["left_rim"]["x"], pts["breakout"]["x"]], [rim_y, rim_y], dash="dash"),
        mk([pts[k]["x"] for k in keys], [pts[k]["y"] for k in keys], "diamond"),
        star(pts["breakout"]["x"], pts["breakout"]["y"]),
    ]


register(Pattern("cup_without_handle", "Cup Without Handle", "chart", "bull",
                 "#7e57c2", _detect, _draw, lambda p: p["points"]["breakout"]["x"]))
