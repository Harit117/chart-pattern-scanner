"""
Head & Shoulders Pattern Detector (Detection Only)
===================================================
Swing-point based detector for Head & Shoulders top patterns.

Structural requirements enforced:
  - Five alternating swing highs / swing lows  (LS, T1, Head, T2, RS)
  - Head is the highest swing high
  - Shoulders are within a tolerance band of each other
  - Head must be meaningfully higher than both shoulders
  - Neckline slope is bounded (not too steep)
  - Pattern spans a configurable bar range
  - Optional: breakdown confirmation below neckline
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional
import warnings

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

@dataclass
class HSConfig:
    # Swing detection
    atr_period: int = 14
    swing_order: int = 4

    min_pattern_bars: int = 20
    max_pattern_bars: int = 120

    # ── Shoulder symmetry ──────────────────────────────────────────
    # Shoulders should sit at a similar PRICE LEVEL and have a similar
    # HEIGHT above the neckline, and form over a similar amount of TIME.
    shoulder_price_tol: float = 0.08      # |LS-RS| / avg_shoulder ≤ 8%
    max_height_asymmetry: float = 0.50    # |Lheight-Rheight| / max ≤ 50%
    time_symmetry_tol: float = 0.40       # |t1-t2| / max(t1,t2) ≤ 40%

    # ── Head ───────────────────────────────────────────────────────
    min_head_prominence_pct: float = 0.02   # head ≥2% above avg shoulder
    min_head_prominence_atr: float = 1.5    # …and ≥1.5 ATR above it

    # ── Neckline ───────────────────────────────────────────────────
    max_neckline_slope_pct: float = 0.003   # roughly horizontal / gentle (per bar)
    max_neckline_level_diff: float = 0.04   # the two troughs within 4% (total)

    # ── Prior uptrend (it's a REVERSAL) ────────────────────────────
    require_prior_uptrend: bool = True
    uptrend_lookback: int = 40
    min_prior_advance_pct: float = 0.05     # ≥5% rise into the head

    # ── Breakdown confirmation ─────────────────────────────────────
    require_breakdown: bool = True
    breakdown_search_bars: int = 25
    breakdown_atr_buffer: float = 0.10

    min_gap_bars: int = 15


# ─────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────

@dataclass
class HSPattern:
    left_shoulder_idx: int
    left_trough_idx: int
    head_idx: int
    right_trough_idx: int
    right_shoulder_idx: int

    left_shoulder_price: float
    head_price: float
    right_shoulder_price: float

    neckline_left_y: float
    neckline_right_y: float
    neckline_slope: float

    breakdown_idx: Optional[int] = None
    breakdown_price: Optional[float] = None

    shoulder_symmetry: float = 0.0
    head_prominence: float = 0.0
    pattern_bars: int = 0
    time_symmetry: float = 0.0
    prior_advance: float = 0.0
    quality_score: float = 0.0

    @property
    def start_idx(self):
        return self.left_shoulder_idx

    @property
    def end_idx(self):
        return self.right_shoulder_idx


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def _find_swing_highs(prices: np.ndarray, order: int) -> List[int]:
    return [
        i for i in range(order, len(prices) - order)
        if all(prices[i] >= prices[i - j] for j in range(1, order + 1))
        and all(prices[i] >= prices[i + j] for j in range(1, order + 1))
    ]


def _find_swing_lows(prices: np.ndarray, order: int) -> List[int]:
    return [
        i for i in range(order, len(prices) - order)
        if all(prices[i] <= prices[i - j] for j in range(1, order + 1))
        and all(prices[i] <= prices[i + j] for j in range(1, order + 1))
    ]


def _neckline_at(slope: float, anchor_x: int, anchor_y: float,
                 target_x: int) -> float:
    return anchor_y + slope * (target_x - anchor_x)


# ─────────────────────────────────────────────
# Detection
# ─────────────────────────────────────────────

def detect_head_shoulders(df: pd.DataFrame,
                          cfg: Optional[HSConfig] = None) -> dict:
    """Detect Head & Shoulders top patterns.

    Returns dict with keys ``detected`` (bool) and ``patterns`` (list).
    Each pattern dict matches the schema used by views.py.
    """
    if cfg is None:
        cfg = HSConfig()

    n = len(df)
    if n < cfg.min_pattern_bars + cfg.atr_period:
        return {"detected": False, "patterns": []}

    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    close = df["Close"].values.astype(float)
    atr = _compute_atr(df, cfg.atr_period)

    swing_highs = _find_swing_highs(high, cfg.swing_order)
    swing_lows = _find_swing_lows(low, cfg.swing_order)

    if len(swing_highs) < 3 or len(swing_lows) < 2:
        return {"detected": False, "patterns": []}

    candidates: List[HSPattern] = []

    for i in range(len(swing_highs)):
        for j in range(i + 1, len(swing_highs)):
            for k in range(j + 1, len(swing_highs)):
                ls_idx = swing_highs[i]
                hd_idx = swing_highs[j]
                rs_idx = swing_highs[k]

                span = rs_idx - ls_idx
                if span < cfg.min_pattern_bars or span > cfg.max_pattern_bars:
                    continue

                ls_price = high[ls_idx]
                hd_price = high[hd_idx]
                rs_price = high[rs_idx]

                # ── Head must be the GLOBAL high of the pattern window ──
                # (nothing in between may poke above it)
                if hd_price < high[ls_idx:rs_idx + 1].max() - 1e-9:
                    continue
                if hd_price <= ls_price or hd_price <= rs_price:
                    continue

                # ── Shoulder symmetry: price level ──
                avg_shoulder = (ls_price + rs_price) / 2.0
                if avg_shoulder <= 0:
                    continue
                shoulder_diff = abs(ls_price - rs_price) / avg_shoulder
                if shoulder_diff > cfg.shoulder_price_tol:
                    continue

                # ── Shoulder symmetry: height above the head's base ──
                l_height = hd_price - ls_price
                r_height = hd_price - rs_price
                if l_height <= 0 or r_height <= 0:
                    continue
                height_asym = abs(l_height - r_height) / max(l_height, r_height)
                if height_asym > cfg.max_height_asymmetry:
                    continue

                # ── Shoulder symmetry: time ──
                t1, t2 = hd_idx - ls_idx, rs_idx - hd_idx
                if t1 <= 0 or t2 <= 0:
                    continue
                time_sym = abs(t1 - t2) / max(t1, t2)
                if time_sym > cfg.time_symmetry_tol:
                    continue

                # ── Head prominence (% and ATR) ──
                head_prom = (hd_price - avg_shoulder) / avg_shoulder
                if head_prom < cfg.min_head_prominence_pct:
                    continue
                hd_atr = float(atr.iloc[hd_idx])
                if hd_atr <= 0 or (hd_price - avg_shoulder) / hd_atr < \
                        cfg.min_head_prominence_atr:
                    continue

                # ── Troughs (reaction lows) bounding the head ──
                t1_cands = [s for s in swing_lows if ls_idx < s < hd_idx]
                t2_cands = [s for s in swing_lows if hd_idx < s < rs_idx]
                if not t1_cands or not t2_cands:
                    continue
                t1_idx = min(t1_cands, key=lambda s: low[s])
                t2_idx = min(t2_cands, key=lambda s: low[s])

                # ── Neckline through the two troughs; must be ~horizontal ──
                neck_left_y = low[t1_idx]
                neck_right_y = low[t2_idx]
                neck_dx = t2_idx - t1_idx
                if neck_dx == 0:
                    continue
                neck_slope = (neck_right_y - neck_left_y) / neck_dx
                ref_price = close[hd_idx]
                if ref_price > 0 and \
                        abs(neck_slope) / ref_price > cfg.max_neckline_slope_pct:
                    continue
                # The two troughs must sit at a similar level (horizontal-ish
                # neckline) regardless of how long the pattern is.
                avg_trough = (neck_left_y + neck_right_y) / 2.0
                if avg_trough <= 0 or \
                        abs(neck_left_y - neck_right_y) / avg_trough > \
                        cfg.max_neckline_level_diff:
                    continue

                # All three peaks must sit above the neckline
                if any(price <= _neckline_at(neck_slope, t1_idx, neck_left_y, idx)
                       for idx, price in [(ls_idx, ls_price), (hd_idx, hd_price),
                                          (rs_idx, rs_price)]):
                    continue

                # ── Prior uptrend (reversal context) ──
                prior_advance = 0.0
                if cfg.require_prior_uptrend:
                    pre_start = max(0, ls_idx - cfg.uptrend_lookback)
                    if ls_idx - pre_start < 5:
                        continue
                    prior_low = float(low[pre_start:ls_idx + 1].min())
                    if prior_low <= 0:
                        continue
                    prior_advance = (hd_price - prior_low) / prior_low
                    if prior_advance < cfg.min_prior_advance_pct:
                        continue

                # ── Breakdown below the neckline ──
                bd_idx = None
                bd_price = None
                if cfg.require_breakdown:
                    cur_atr = atr.iloc[rs_idx]
                    search_end = min(rs_idx + cfg.breakdown_search_bars, n)
                    for b in range(rs_idx + 1, search_end):
                        neck_b = _neckline_at(neck_slope, t1_idx, neck_left_y, b)
                        if close[b] < neck_b - cfg.breakdown_atr_buffer * cur_atr:
                            bd_idx = b
                            bd_price = float(close[b])
                            break
                    if bd_idx is None:
                        continue

                # ── Composite quality (higher = better) ──
                quality = (head_prom
                           - 0.5 * shoulder_diff
                           - 0.3 * height_asym
                           - 0.3 * time_sym
                           - abs(neck_slope) / ref_price if ref_price else 0.0)

                candidates.append(HSPattern(
                    left_shoulder_idx=ls_idx,
                    left_trough_idx=t1_idx,
                    head_idx=hd_idx,
                    right_trough_idx=t2_idx,
                    right_shoulder_idx=rs_idx,
                    left_shoulder_price=float(ls_price),
                    head_price=float(hd_price),
                    right_shoulder_price=float(rs_price),
                    neckline_left_y=float(neck_left_y),
                    neckline_right_y=float(neck_right_y),
                    neckline_slope=float(neck_slope),
                    breakdown_idx=bd_idx,
                    breakdown_price=bd_price,
                    shoulder_symmetry=float(shoulder_diff),
                    head_prominence=float(head_prom),
                    pattern_bars=span,
                    time_symmetry=float(time_sym),
                    prior_advance=float(prior_advance),
                    quality_score=float(quality),
                ))

    # Deduplicate — keep the best pattern in each region and reject any
    # candidate whose span overlaps a kept one or reuses its key points.
    candidates.sort(key=lambda p: p.quality_score, reverse=True)
    keep: List[HSPattern] = []
    for c in candidates:
        c_pts = {c.left_shoulder_idx, c.left_trough_idx, c.head_idx,
                 c.right_trough_idx, c.right_shoulder_idx}
        clash = False
        for k in keep:
            if c.left_shoulder_idx <= k.right_shoulder_idx and \
               k.left_shoulder_idx <= c.right_shoulder_idx:
                clash = True
                break
            k_pts = {k.left_shoulder_idx, k.left_trough_idx, k.head_idx,
                     k.right_trough_idx, k.right_shoulder_idx}
            if c_pts & k_pts:
                clash = True
                break
        if not clash:
            keep.append(c)
    keep.sort(key=lambda p: p.start_idx)

    # Convert to dict schema
    patterns_out = []
    for p in keep:
        patterns_out.append({
            "type": "head_shoulders",
            "points": {
                "left_shoulder": {"x": p.left_shoulder_idx,
                                  "y": p.left_shoulder_price},
                "head":          {"x": p.head_idx,
                                  "y": p.head_price},
                "right_shoulder": {"x": p.right_shoulder_idx,
                                   "y": p.right_shoulder_price},
            },
            "lines": {
                "neckline": [
                    {"x": p.left_trough_idx, "y": p.neckline_left_y},
                    {"x": p.right_trough_idx, "y": p.neckline_right_y},
                ],
            },
            "meta": {
                "shoulder_symmetry": round(p.shoulder_symmetry, 4),
                "head_prominence": round(p.head_prominence, 4),
                "time_symmetry": round(p.time_symmetry, 4),
                "prior_advance": round(p.prior_advance, 4),
                "quality_score": round(p.quality_score, 4),
                "pattern_bars": p.pattern_bars,
                "neckline_slope": round(p.neckline_slope, 6),
                "breakdown_idx": p.breakdown_idx,
                "breakdown_price": p.breakdown_price,
            },
        })

    return {"detected": len(patterns_out) > 0, "patterns": patterns_out}

# ── drawing + registration ──────────────────────────────────────────────
from patternscan._render import ln, mk, star
from patternscan.registry import Pattern, register


def _detect(df):
    return detect_head_shoulders(df, HSConfig(require_breakdown=True))["patterns"]


def _entry(p):
    return p["meta"].get("breakdown_idx")


def _draw(df, p):
    pts, neck = p["points"], p["lines"]["neckline"]
    fx = [pts["left_shoulder"]["x"], neck[0]["x"], pts["head"]["x"],
          neck[1]["x"], pts["right_shoulder"]["x"]]
    fy = [pts["left_shoulder"]["y"], neck[0]["y"], pts["head"]["y"],
          neck[1]["y"], pts["right_shoulder"]["y"]]
    bd = _entry(p)
    return [
        ln(fx, fy), mk(fx, fy, "diamond"),
        ln([neck[0]["x"], neck[1]["x"]], [neck[0]["y"], neck[1]["y"]], dash="dot"),
        star(bd, float(df["Close"].iloc[bd])),
    ]


register(Pattern("head_shoulders", "Head & Shoulders", "chart", "bear", "#e53935",
                 _detect, _draw, _entry))
