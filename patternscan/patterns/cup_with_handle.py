"""
Cup With Handle — Curvature-First Detector
===========================================
A different detection philosophy from cup_with_handle.py.

The original picks two swing-high rims and the lowest swing low between them,
then bolts on roundness checks. Here the CURVE drives everything:

  1. Between two rim candidates, fit a parabola  y = A·t² + B·t + C  to price
     (t normalised to [0, 1] across the span).
  2. The cup is ACCEPTED only if that parabola is a real bowl:
       - opens upward (A > 0)
       - fits the price well (high R²)  → the price literally follows a curve
       - its vertex (the mathematical cup low) sits near the middle
       - the arms are balanced (vertex centred ⇒ symmetric by construction)
  3. The cup low is the PARABOLA VERTEX, not a swing point.
  4. A shallow handle must form in the upper part of the right side.
  5. Breakout above the rim confirms it.

Because the parabola is what's validated, the SAME parabola is returned as
sampled points ("curve") so the plot draws the literal detected curve.

Output schema mirrors cup_with_handle.py plus a "curve" key.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional

import warnings
warnings.filterwarnings("ignore")


@dataclass
class CurvedCupConfig:
    atr_period: int = 14
    swing_order: int = 5

    # Cup span
    min_cup_bars: int = 25
    max_cup_bars: int = 150

    # Curve / bowl quality
    min_curve_r2: float = 0.70           # price must follow the parabola
    min_curvature: float = 0.15          # A (on the depth-normalised fit) — real bowl
    vertex_center_tol: float = 0.18      # vertex must sit in 0.5 ± tol of the span

    # Cup geometry
    min_cup_depth_pct: float = 0.08
    max_cup_depth_pct: float = 0.40
    rim_tolerance_pct: float = 0.06      # right rim within X% of left rim
    max_rim_violation_frac: float = 0.08 # price rarely breaches the rim mid-cup

    # Handle (upper-right shallow pullback)
    min_handle_bars: int = 4
    max_handle_bars: int = 35
    max_handle_depth_pct: float = 0.50   # handle ≤ 50% of cup depth
    min_handle_depth_pct: float = 0.03
    handle_upper_frac: float = 0.5       # handle low must stay in upper half of cup

    # Breakout
    breakout_search_bars: int = 20
    breakout_atr_buffer: float = 0.10

    # Prior uptrend
    trend_lookback: int = 50
    min_trend_gain_pct: float = 0.05

    # Dedup
    min_gap_bars: int = 20


@dataclass
class CurvedCup:
    left_rim_idx: int
    cup_low_idx: int          # bar nearest the parabola vertex
    right_rim_idx: int
    handle_low_idx: int
    breakout_idx: int

    left_rim_price: float
    cup_low_price: float       # fitted vertex price
    right_rim_price: float
    handle_low_price: float
    breakout_price: float

    cup_depth_pct: float
    handle_depth_pct: float
    curve_r2: float
    curvature: float
    vertex_pos: float
    symmetry: float
    pattern_bars: int

    curve_x: List[int]
    curve_y: List[float]


def _compute_atr(df, period=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
                   axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def _swing_highs(prices, order):
    return [i for i in range(order, len(prices) - order)
            if all(prices[i] >= prices[i - j] for j in range(1, order + 1))
            and all(prices[i] >= prices[i + j] for j in range(1, order + 1))]


def _fit_bowl(y: np.ndarray):
    """
    Fit y = A·t² + B·t + C with t in [0, 1]. Return (A, B, C, r2, vertex_t).
    A normalised so it is comparable across price levels: we fit on prices
    divided by their mean, so A is in 'fraction of mean price' units.
    """
    n = len(y)
    t = np.linspace(0.0, 1.0, n)
    scale = y.mean() if y.mean() != 0 else 1.0
    yn = y / scale
    A, B, C = np.polyfit(t, yn, 2)
    pred = A * t ** 2 + B * t + C
    ss_res = float(np.sum((yn - pred) ** 2))
    ss_tot = float(np.sum((yn - yn.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    vertex_t = -B / (2 * A) if A != 0 else 0.5
    # return curve in real price units too
    curve_real = (A * t ** 2 + B * t + C) * scale
    return A, B, C, r2, vertex_t, curve_real


def detect_curved_cup_with_handle(df: pd.DataFrame,
                                  cfg: Optional[CurvedCupConfig] = None) -> dict:
    if cfg is None:
        cfg = CurvedCupConfig()

    n = len(df)
    if n < cfg.min_cup_bars + cfg.min_handle_bars + cfg.atr_period:
        return {"detected": False, "patterns": []}

    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    close = df["Close"].values.astype(float)
    atr = _compute_atr(df, cfg.atr_period)

    sh = _swing_highs(high, cfg.swing_order)
    if len(sh) < 2:
        return {"detected": False, "patterns": []}

    candidates: List[CurvedCup] = []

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

            if A <= cfg.min_curvature:          # must be a real upward bowl
                continue
            if r2 < cfg.min_curve_r2:            # price must follow the curve
                continue
            if not (0.5 - cfg.vertex_center_tol <= vt <= 0.5 + cfg.vertex_center_tol):
                continue                          # vertex must be centred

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

            # Symmetry of the two arms (vertex-centred ⇒ ~1; report it anyway)
            left_dur, right_dur = cl_idx - lr, rr - cl_idx
            hi_dur = max(left_dur, right_dur)
            symmetry = min(left_dur, right_dur) / hi_dur if hi_dur > 0 else 0.0

            # Prior uptrend
            ts = max(0, lr - cfg.trend_lookback)
            if lr - ts < 10 or close[ts] == 0:
                continue
            if (close[lr] - close[ts]) / close[ts] < cfg.min_trend_gain_pct:
                continue

            # ── Handle: shallow pullback in the upper-right ──
            h_end = min(rr + cfg.max_handle_bars, n - 1)
            if h_end - rr < cfg.min_handle_bars:
                continue
            hwin = low[rr + 1:h_end + 1]
            if len(hwin) == 0:
                continue
            hl_rel = int(np.argmin(hwin))
            hl_idx = rr + 1 + hl_rel
            hl_price = float(low[hl_idx])
            if hl_idx - rr < cfg.min_handle_bars:
                continue

            cup_drop = rim_level - vy
            handle_drop = rr_p - hl_price
            if cup_drop <= 0:
                continue
            handle_ratio = handle_drop / cup_drop
            if handle_ratio < cfg.min_handle_depth_pct or handle_ratio > cfg.max_handle_depth_pct:
                continue
            # handle must stay in the UPPER part of the cup
            if hl_price < rim_level - cfg.handle_upper_frac * cup_drop:
                continue

            # ── Breakout above the rim ──
            bo_th = rim_level + cfg.breakout_atr_buffer * atr.iloc[hl_idx]
            b_end = min(hl_idx + cfg.breakout_search_bars, n)
            bo_idx = None
            for b in range(hl_idx + 1, b_end):
                if close[b] > bo_th:
                    bo_idx = b
                    break
            if bo_idx is None:
                continue

            candidates.append(CurvedCup(
                left_rim_idx=lr, cup_low_idx=cl_idx, right_rim_idx=rr,
                handle_low_idx=hl_idx, breakout_idx=bo_idx,
                left_rim_price=float(lr_p), cup_low_price=float(vy),
                right_rim_price=float(rr_p), handle_low_price=hl_price,
                breakout_price=float(close[bo_idx]),
                cup_depth_pct=float(depth), handle_depth_pct=float(handle_ratio),
                curve_r2=float(r2), curvature=float(A), vertex_pos=float(vt),
                symmetry=float(symmetry), pattern_bars=bo_idx - lr,
                curve_x=list(range(lr, rr + 1)),
                curve_y=[float(v) for v in curve_real],
            ))

    # Dedup — keep the best-fitting bowl per region
    candidates.sort(key=lambda p: p.curve_r2, reverse=True)
    keep: List[CurvedCup] = []
    for c in candidates:
        if not any(abs(c.cup_low_idx - k.cup_low_idx) < cfg.min_gap_bars for k in keep):
            keep.append(c)
    keep.sort(key=lambda p: p.left_rim_idx)

    out = []
    for p in keep:
        out.append({
            "type": "cup_with_handle_curved",
            "points": {
                "left_rim":   {"x": p.left_rim_idx,   "y": p.left_rim_price},
                "cup_low":    {"x": p.cup_low_idx,     "y": p.cup_low_price},
                "right_rim":  {"x": p.right_rim_idx,   "y": p.right_rim_price},
                "handle_low": {"x": p.handle_low_idx,  "y": p.handle_low_price},
                "breakout":   {"x": p.breakout_idx,     "y": p.breakout_price},
            },
            "curve": {"x": p.curve_x, "y": p.curve_y},
            "meta": {
                "cup_depth_pct": round(p.cup_depth_pct, 4),
                "handle_depth_pct": round(p.handle_depth_pct, 4),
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
    return detect_curved_cup_with_handle(df)["patterns"]


def _draw(df, p):
    pts, curve = p["points"], p["curve"]
    rim_y = max(pts["left_rim"]["y"], pts["right_rim"]["y"])
    keys = ["left_rim", "cup_low", "right_rim", "handle_low"]
    return [
        ln(curve["x"], curve["y"]),
        ln([pts["left_rim"]["x"], pts["breakout"]["x"]], [rim_y, rim_y], dash="dash"),
        mk([pts[k]["x"] for k in keys], [pts[k]["y"] for k in keys], "diamond"),
        star(pts["breakout"]["x"], pts["breakout"]["y"]),
    ]


register(Pattern("cup_with_handle", "Cup With Handle", "chart", "bull", "#ec407a",
                 _detect, _draw, lambda p: p["points"]["breakout"]["x"]))
