"""
Double Bottom / Double Top Detector (Detection Only)
====================================================
Double Bottom (W, bullish): two swing lows at a similar level with a peak
between them; confirmed by a close ABOVE that peak (the neckline). Should
reverse a prior downtrend.

Double Top (M, bearish): two swing highs at a similar level with a trough
between them; confirmed by a close BELOW that trough. Should reverse a prior
uptrend.

Both bottoms detected from swing lows, both tops from swing highs.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
import warnings

warnings.filterwarnings("ignore")


@dataclass
class DoubleConfig:
    atr_period: int = 14
    swing_order: int = 4
    min_pattern_bars: int = 15
    max_pattern_bars: int = 120

    level_tolerance_pct: float = 0.03      # the two lows/highs within 3%
    min_mid_prominence_pct: float = 0.06   # middle peak/trough ≥6% from the pair
    min_mid_prominence_atr: float = 2.5

    require_prior_trend: bool = True
    trend_lookback: int = 40
    min_prior_move_pct: float = 0.08

    breakout_search_bars: int = 25
    breakout_atr_buffer: float = 0.10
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


def detect_double(df: pd.DataFrame, cfg: Optional[DoubleConfig] = None) -> dict:
    if cfg is None:
        cfg = DoubleConfig()
    n = len(df)
    if n < cfg.min_pattern_bars + cfg.atr_period:
        return {"detected": False, "patterns": []}

    high = df["High"].values.astype(float)
    low = df["Low"].values.astype(float)
    close = df["Close"].values.astype(float)
    atr = _atr(df, cfg.atr_period)
    sh = _swing_highs(high, cfg.swing_order)
    sl = _swing_lows(low, cfg.swing_order)

    candidates = []

    # ── Double Bottom (W) ─────────────────────────────────────────
    for a in range(len(sl)):
        for b in range(a + 1, len(sl)):
            i1, i2 = sl[a], sl[b]
            span = i2 - i1
            if span < cfg.min_pattern_bars or span > cfg.max_pattern_bars:
                continue
            y1, y2 = low[i1], low[i2]
            avg = (y1 + y2) / 2.0
            if avg <= 0 or abs(y1 - y2) / avg > cfg.level_tolerance_pct:
                continue
            mids = [s for s in sh if i1 < s < i2]
            if not mids:
                continue
            mid = max(mids, key=lambda s: high[s])
            mid_y = high[mid]
            prom = (mid_y - avg) / avg
            if prom < cfg.min_mid_prominence_pct:
                continue
            a_atr = float(atr.iloc[mid])
            if a_atr <= 0 or (mid_y - avg) / a_atr < cfg.min_mid_prominence_atr:
                continue
            # clean W: the two lows define the floor — nothing between them may
            # dip meaningfully below them
            if low[i1:i2 + 1].min() < avg * (1.0 - cfg.level_tolerance_pct):
                continue
            prior_move = 0.0
            if cfg.require_prior_trend:
                ps = max(0, i1 - cfg.trend_lookback)
                if i1 - ps < 5:
                    continue
                prior_high = float(high[ps:i1 + 1].max())
                prior_move = (prior_high - min(y1, y2)) / prior_high if prior_high > 0 else 0
                if prior_move < cfg.min_prior_move_pct:
                    continue
            thr = mid_y + cfg.breakout_atr_buffer * atr.iloc[i2]
            bo = None
            for x in range(i2 + 1, min(i2 + cfg.breakout_search_bars, n)):
                if close[x] > thr:
                    bo = x
                    break
            if bo is None:
                continue
            candidates.append({
                "type": "double_bottom", "direction": "bull",
                "_first": i1, "_last": i2, "_prom": prom,
                "points": {
                    "p1": {"x": i1, "y": float(y1)}, "mid": {"x": mid, "y": float(mid_y)},
                    "p2": {"x": i2, "y": float(y2)},
                    "breakout": {"x": bo, "y": float(close[bo])},
                },
                "lines": {"neckline": [{"x": i1, "y": float(mid_y)},
                                       {"x": bo, "y": float(mid_y)}]},
                "meta": {"level_diff": round(abs(y1 - y2) / avg, 4),
                         "mid_prominence": round(prom, 4),
                         "prior_move": round(prior_move, 4), "pattern_bars": span},
            })

    # ── Double Top (M) ────────────────────────────────────────────
    for a in range(len(sh)):
        for b in range(a + 1, len(sh)):
            i1, i2 = sh[a], sh[b]
            span = i2 - i1
            if span < cfg.min_pattern_bars or span > cfg.max_pattern_bars:
                continue
            y1, y2 = high[i1], high[i2]
            avg = (y1 + y2) / 2.0
            if avg <= 0 or abs(y1 - y2) / avg > cfg.level_tolerance_pct:
                continue
            mids = [s for s in sl if i1 < s < i2]
            if not mids:
                continue
            mid = min(mids, key=lambda s: low[s])
            mid_y = low[mid]
            prom = (avg - mid_y) / avg
            if prom < cfg.min_mid_prominence_pct:
                continue
            a_atr = float(atr.iloc[mid])
            if a_atr <= 0 or (avg - mid_y) / a_atr < cfg.min_mid_prominence_atr:
                continue
            # clean M: the two highs define the ceiling — nothing between them
            # may poke meaningfully above them
            if high[i1:i2 + 1].max() > avg * (1.0 + cfg.level_tolerance_pct):
                continue
            prior_move = 0.0
            if cfg.require_prior_trend:
                ps = max(0, i1 - cfg.trend_lookback)
                if i1 - ps < 5:
                    continue
                prior_low = float(low[ps:i1 + 1].min())
                prior_move = (max(y1, y2) - prior_low) / prior_low if prior_low > 0 else 0
                if prior_move < cfg.min_prior_move_pct:
                    continue
            thr = mid_y - cfg.breakout_atr_buffer * atr.iloc[i2]
            bo = None
            for x in range(i2 + 1, min(i2 + cfg.breakout_search_bars, n)):
                if close[x] < thr:
                    bo = x
                    break
            if bo is None:
                continue
            candidates.append({
                "type": "double_top", "direction": "bear",
                "_first": i1, "_last": i2, "_prom": prom,
                "points": {
                    "p1": {"x": i1, "y": float(y1)}, "mid": {"x": mid, "y": float(mid_y)},
                    "p2": {"x": i2, "y": float(y2)},
                    "breakout": {"x": bo, "y": float(close[bo])},
                },
                "lines": {"neckline": [{"x": i1, "y": float(mid_y)},
                                       {"x": bo, "y": float(mid_y)}]},
                "meta": {"level_diff": round(abs(y1 - y2) / avg, 4),
                         "mid_prominence": round(prom, 4),
                         "prior_move": round(prior_move, 4), "pattern_bars": span},
            })

    candidates.sort(key=lambda c: c["_prom"], reverse=True)
    keep = []
    for c in candidates:
        if not any(c["_first"] <= k["_last"] and k["_first"] <= c["_last"] for k in keep):
            keep.append(c)
    keep.sort(key=lambda c: c["_first"])
    for c in keep:
        del c["_first"], c["_last"], c["_prom"]
    return {"detected": len(keep) > 0, "patterns": keep}


# ── drawing + registration ──────────────────────────────────────────────
from patternscan._render import ln, mk, star
from patternscan.registry import Pattern, register


def _detect(df):
    return detect_double(df)["patterns"]


def _draw(df, p):
    pts, neck = p["points"], p["lines"]["neckline"]
    sx = [pts["p1"]["x"], pts["mid"]["x"], pts["p2"]["x"]]
    sy = [pts["p1"]["y"], pts["mid"]["y"], pts["p2"]["y"]]
    return [
        ln(sx, sy), mk(sx, sy, "diamond"),
        ln([neck[0]["x"], neck[1]["x"]], [neck[0]["y"], neck[1]["y"]], dash="dot"),
        star(pts["breakout"]["x"], pts["breakout"]["y"]),
    ]


register(Pattern("double", "Double Bottom/Top", "chart", "both", "#42a5f5",
                 _detect, _draw, lambda p: p["points"]["breakout"]["x"]))
