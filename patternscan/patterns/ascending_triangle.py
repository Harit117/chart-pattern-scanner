"""
Ascending Triangle Pattern Detector (Detection Only)
=====================================================
Detects ascending triangle patterns (flat resistance + rising support)
with regime-adaptive parameters.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import warnings

warnings.filterwarnings("ignore")


@dataclass
class TriangleConfig:
    atr_period: int = 14
    swing_order: int = 3
    min_touches_resistance: int = 2
    min_higher_lows: int = 2
    resistance_tolerance_atr: float = 0.35
    ascending_pct: float = 0.60
    min_triangle_bars: int = 10
    max_triangle_bars: int = 80
    min_slope_per_bar: float = 0.00005
    max_slope_per_bar: float = 0.05
    min_convergence_ratio: float = 0.20
    max_convergence_ratio: float = 0.85
    breakout_atr_buffer: float = 0.10
    breakout_volume_mult: float = 1.0
    min_trend_strength: float = -0.10
    trend_sma_period: int = 50
    max_noise: float = 0.80
    forward_bars: int = 15
    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.0
    # ── Shape-quality gates (reject things that aren't really triangles) ──
    min_support_r2: float = 0.50          # lows must lie on a line, not scatter
    max_support_violation_frac: float = 0.20   # ≤20% of bars may pierce support
    max_support_violation_depth_atr: float = 1.5  # deepest pierce, in ATR
    min_rise_ratio: float = 0.30          # support must close ≥30% of the gap
    require_low_in_first_half: bool = True     # deepest low must be early (no V)


REGIME_PRESETS: Dict[str, dict] = {
    "low_vol": dict(
        swing_order=3, min_touches_resistance=2, min_higher_lows=2,
        resistance_tolerance_atr=0.35, ascending_pct=0.55,
        min_triangle_bars=10, max_triangle_bars=140, min_slope_per_bar=0.00003,
        min_convergence_ratio=0.10, max_convergence_ratio=0.85,
        breakout_atr_buffer=0.05, breakout_volume_mult=1.1,
        min_trend_strength=-0.12, max_noise=0.75,
    ),
    "medium_vol": dict(
        swing_order=2, min_touches_resistance=2, min_higher_lows=2,
        resistance_tolerance_atr=0.45, ascending_pct=0.50,
        min_triangle_bars=6, max_triangle_bars=120, min_slope_per_bar=0.00002,
        min_convergence_ratio=0.10, max_convergence_ratio=0.90,
        breakout_atr_buffer=0.08, breakout_volume_mult=1.0,
        min_trend_strength=-0.20, max_noise=0.85,
    ),
    "high_vol": dict(
        swing_order=2, min_touches_resistance=2, min_higher_lows=2,
        resistance_tolerance_atr=0.55, ascending_pct=0.45,
        min_triangle_bars=5, max_triangle_bars=100, min_slope_per_bar=0.00001,
        min_convergence_ratio=0.10, max_convergence_ratio=0.95,
        breakout_atr_buffer=0.12, breakout_volume_mult=1.0,
        min_trend_strength=-0.25, max_noise=0.90,
    ),
}


def make_config(regime: str = "medium_vol", **overrides) -> TriangleConfig:
    cfg = TriangleConfig()
    preset = REGIME_PRESETS.get(regime, {})
    for k, v in preset.items():
        setattr(cfg, k, v)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def compute_trend_strength(df: pd.DataFrame, sma_period: int, atr: pd.Series) -> pd.Series:
    sma = df["Close"].rolling(sma_period, min_periods=1).mean()
    slope = sma.diff(5) / 5
    return slope / atr.replace(0, np.nan)


def compute_noise(df: pd.DataFrame, lookback: int = 10) -> pd.Series:
    close = df["Close"]
    net = (close - close.shift(lookback)).abs()
    total = close.diff().abs().rolling(lookback, min_periods=1).sum()
    return (1 - net / total.replace(0, np.nan)).fillna(1.0)


def find_swing_highs(prices: pd.Series, order: int) -> List[int]:
    vals = prices.values
    return [i for i in range(order, len(vals) - order)
            if all(vals[i] >= vals[i - j] for j in range(1, order + 1))
            and all(vals[i] >= vals[i + j] for j in range(1, order + 1))]


def find_swing_lows(prices: pd.Series, order: int) -> List[int]:
    vals = prices.values
    return [i for i in range(order, len(vals) - order)
            if all(vals[i] <= vals[i - j] for j in range(1, order + 1))
            and all(vals[i] <= vals[i + j] for j in range(1, order + 1))]


@dataclass
class AscendingTriangle:
    start_idx: int
    end_idx: int
    breakout_idx: int
    resistance_level: float
    resistance_touches: List[int]
    support_lows: List[int]
    support_slope: float
    support_intercept: float
    convergence_ratio: float
    atr_at_breakout: float
    trend_strength: float
    noise: float
    support_r2: float = 0.0
    support_violation_frac: float = 0.0
    rise_ratio: float = 0.0
    win: Optional[bool] = None
    pnl_atr: Optional[float] = None
    max_gain_atr: Optional[float] = None
    max_loss_atr: Optional[float] = None


def _fit_support_line(lows_idx, low_prices):
    x = np.array(lows_idx, dtype=float)
    y = np.array(low_prices, dtype=float)
    if len(x) < 2:
        return 0.0, y[0] if len(y) else 0.0
    A = np.vstack([x, np.ones(len(x))]).T
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    return slope, intercept


def _support_quality(df, atr, first_touch, last_touch, lows_idx, low_prices,
                     slope, intercept, resistance_level):
    """
    Measure how 'triangle-like' a candidate is. Returns:
      r2            — goodness of fit of the support line to the swing lows
      violation_frac— fraction of bars whose Low pierces >0.5 ATR below support
      violation_depth— deepest pierce below the line, in ATR
      rise_ratio    — how much the support climbs vs the initial gap to resistance
      low_pos       — where the lowest swing low sits (0=first bar, 1=last)
    """
    x = np.array(lows_idx, dtype=float)
    y = np.array(low_prices, dtype=float)

    # R² of the support fit (2 points always fit perfectly; >2 is the real test)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    # How far the actual Lows trade BELOW the fitted support line, in ATR.
    xi = np.arange(first_touch, last_touch + 1)
    support_at = slope * xi + intercept
    lows_all = df["Low"].iloc[first_touch:last_touch + 1].to_numpy(dtype=float)
    atr_seg = atr.iloc[first_touch:last_touch + 1].to_numpy(dtype=float)
    atr_seg = np.where(atr_seg <= 0, np.nan, atr_seg)
    pierce = (support_at - lows_all) / atr_seg        # +ve = below the line
    pierce = np.nan_to_num(pierce, nan=0.0)
    violation_frac = float(np.mean(pierce > 0.5)) if len(pierce) else 1.0
    violation_depth = float(np.max(pierce)) if len(pierce) else 0.0

    # Triangle-ness: support should climb a meaningful share of the initial gap.
    height0 = resistance_level - (slope * first_touch + intercept)
    rise = slope * (last_touch - first_touch)
    rise_ratio = rise / height0 if height0 > 1e-12 else 0.0

    # Deepest low should be early — a late/mid low means a V, not rising support.
    low_pos = float(np.argmin(y)) / max(len(y) - 1, 1)

    return r2, violation_frac, violation_depth, rise_ratio, low_pos


def detect_ascending_triangles(df: pd.DataFrame, cfg: TriangleConfig) -> List[AscendingTriangle]:
    n = len(df)
    if n < cfg.min_triangle_bars + cfg.atr_period + 10:
        return []

    atr = compute_atr(df, cfg.atr_period)
    trend = compute_trend_strength(df, cfg.trend_sma_period, atr)
    noise = compute_noise(df)
    vol_sma = df["Volume"].rolling(20, min_periods=1).mean()

    swing_highs = find_swing_highs(df["High"], cfg.swing_order)
    swing_lows = find_swing_lows(df["Low"], cfg.swing_order)

    if len(swing_highs) < cfg.min_touches_resistance or len(swing_lows) < cfg.min_higher_lows:
        return []

    patterns = []
    used_ranges = set()
    high_prices = np.array([df["High"].iloc[i] for i in swing_highs])

    for anchor_i, anchor_idx in enumerate(swing_highs):
        anchor_price = high_prices[anchor_i]
        anchor_atr = atr.iloc[anchor_idx]
        if anchor_atr == 0:
            continue

        tol = cfg.resistance_tolerance_atr * anchor_atr
        cluster_mask = np.abs(high_prices - anchor_price) <= tol
        cluster_indices = [swing_highs[j] for j in range(len(swing_highs)) if cluster_mask[j]]

        if len(cluster_indices) < cfg.min_touches_resistance:
            continue

        resistance_level = np.mean([df["High"].iloc[i] for i in cluster_indices])
        first_touch = min(cluster_indices)
        last_touch = max(cluster_indices)
        span = last_touch - first_touch

        if span < cfg.min_triangle_bars or span > cfg.max_triangle_bars:
            continue

        range_key = (first_touch // 5, last_touch // 5)
        if range_key in used_ranges:
            continue

        pattern_lows = [i for i in swing_lows if first_touch <= i <= last_touch]
        if len(pattern_lows) < cfg.min_higher_lows:
            continue

        low_prices_list = [df["Low"].iloc[i] for i in pattern_lows]

        if len(low_prices_list) >= 2:
            pairs = list(zip(low_prices_list[:-1], low_prices_list[1:]))
            ascending_count = sum(1 for a, b in pairs if b > a)
            if (ascending_count / len(pairs) if pairs else 0) < cfg.ascending_pct:
                continue

        slope, intercept = _fit_support_line(pattern_lows, low_prices_list)
        price_ref = df["Close"].iloc[last_touch]
        if price_ref > 0:
            slope_norm = slope / price_ref
            if slope_norm < cfg.min_slope_per_bar or slope_norm > cfg.max_slope_per_bar:
                continue

        first_range = resistance_level - (slope * first_touch + intercept)
        last_range = resistance_level - (slope * last_touch + intercept)
        if first_range <= 0:
            continue
        convergence_ratio = last_range / first_range
        if convergence_ratio < cfg.min_convergence_ratio or convergence_ratio > cfg.max_convergence_ratio:
            continue

        # ── Shape-quality gates ──────────────────────────────
        # Reject candidates that aren't really triangles: scattered lows,
        # price piercing through the support line, or near-flat (rectangle)
        # support that never converges toward the resistance.
        r2, viol_frac, viol_depth, rise_ratio, low_pos = _support_quality(
            df, atr, first_touch, last_touch, pattern_lows, low_prices_list,
            slope, intercept, resistance_level)

        if r2 < cfg.min_support_r2:
            continue
        if viol_frac > cfg.max_support_violation_frac:
            continue
        if viol_depth > cfg.max_support_violation_depth_atr:
            continue
        if rise_ratio < cfg.min_rise_ratio:
            continue
        if cfg.require_low_in_first_half and low_pos > 0.5:
            continue

        seg_trend = trend.iloc[first_touch:last_touch + 1].mean()
        if pd.isna(seg_trend):
            seg_trend = 0.0
        if seg_trend < cfg.min_trend_strength:
            continue

        seg_noise = noise.iloc[first_touch:last_touch + 1].mean()
        if pd.isna(seg_noise):
            seg_noise = 1.0
        if seg_noise > cfg.max_noise:
            continue

        breakout_idx = None
        breakout_threshold = resistance_level + cfg.breakout_atr_buffer * atr.iloc[last_touch]
        search_end = min(last_touch + 25, n)
        for b in range(last_touch + 1, search_end):
            if df["Close"].iloc[b] > breakout_threshold:
                if cfg.breakout_volume_mult > 1.0:
                    if vol_sma.iloc[b] > 0 and df["Volume"].iloc[b] >= cfg.breakout_volume_mult * vol_sma.iloc[b]:
                        breakout_idx = b
                        break
                else:
                    breakout_idx = b
                    break

        if breakout_idx is None:
            continue

        bo_atr = atr.iloc[breakout_idx]
        patterns.append(AscendingTriangle(
            start_idx=first_touch, end_idx=last_touch, breakout_idx=breakout_idx,
            resistance_level=resistance_level, resistance_touches=cluster_indices,
            support_lows=pattern_lows, support_slope=slope, support_intercept=intercept,
            convergence_ratio=convergence_ratio, atr_at_breakout=float(bo_atr),
            trend_strength=seg_trend, noise=seg_noise,
            support_r2=float(r2), support_violation_frac=float(viol_frac),
            rise_ratio=float(rise_ratio),
        ))
        used_ranges.add(range_key)

    return _deduplicate(patterns)


def _deduplicate(patterns):
    if not patterns:
        return []
    patterns.sort(key=lambda p: p.start_idx)
    result = [patterns[0]]
    for p in patterns[1:]:
        prev = result[-1]
        if p.start_idx <= prev.end_idx:
            if len(p.resistance_touches) > len(prev.resistance_touches):
                result[-1] = p
        else:
            result.append(p)
    return result


# ── drawing + registration ──────────────────────────────────────────────
from patternscan._render import ln, mk, star
from patternscan.registry import Pattern, register


def _detect(df):
    return detect_ascending_triangles(df, make_config("medium_vol"))


def _draw(df, p):
    shapes = [ln([p.start_idx, p.breakout_idx],
                 [p.resistance_level, p.resistance_level])]
    xr = list(range(p.start_idx, p.end_idx + 1))
    shapes.append(ln(xr, [p.support_slope * x + p.support_intercept for x in xr]))
    shapes.append(mk(p.resistance_touches,
                     [df["High"].iloc[i] for i in p.resistance_touches], "triangle-down"))
    shapes.append(mk(p.support_lows,
                     [df["Low"].iloc[i] for i in p.support_lows], "triangle-up"))
    shapes.append(star(p.breakout_idx, float(df["Close"].iloc[p.breakout_idx])))
    return shapes


register(Pattern("ascending_triangle", "Ascending Triangle", "chart", "bull",
                 "#26c6da", _detect, _draw, lambda p: p.breakout_idx))
