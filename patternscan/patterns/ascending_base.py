"""
Ascending Base Pullback Pattern Detector (Detection Only)
=========================================================
Regime-adaptive model for detecting ascending base patterns.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List
from scipy import stats
import warnings

warnings.filterwarnings("ignore")


@dataclass
class Pattern:
    start_idx: int
    end_idx: int
    breakout_idx: int
    base_high: float
    base_low: float
    breakout_price: float
    trend_strength: float
    noise: float
    atr_ratio: float
    atr_contraction: float
    pivot_idxs: List[int]      # ascending swing-low indices forming the base
    pivot_lows: List[float]    # their low prices


class AscendingBaseDetector:
    def __init__(
        self,
        k1: float = 0.3, k2: float = 6.0,
        k_b: float = 0.20, k_t: float = 0.03, k_n: float = 0.70,
        atr_period: int = 14, trend_lookback: int = 50,
        base_min_bars: int = 7, base_max_bars: int = 65,
        swing_n: int = 3, min_swing_lows: int = 3,
        atr_contraction_max: float = 1.10,
    ):
        self.k1 = k1
        self.k2 = k2
        self.k_b = k_b
        self.k_t = k_t
        self.k_n = k_n
        self.atr_period = atr_period
        self.trend_lookback = trend_lookback
        self.base_min_bars = base_min_bars
        self.base_max_bars = base_max_bars
        self.swing_n = swing_n
        self.min_swing_lows = min_swing_lows
        self.atr_contraction_max = atr_contraction_max

    @staticmethod
    def _atr(high, low, close, period):
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        return tr.ewm(span=period, min_periods=period).mean()

    def compute_atr(self, df, period=None):
        p = period or self.atr_period
        return self._atr(df["High"], df["Low"], df["Close"], p)

    def _trend_strength(self, close_arr):
        n = len(close_arr)
        if n < 5:
            return 0.0
        gain = (close_arr[-1] - close_arr[0]) / close_arr[0]
        sma = np.mean(close_arr)
        rel_sma = (close_arr[-1] - sma) / sma
        up_bars = np.sum(np.diff(close_arr) > 0) / max(n - 1, 1)
        score = 0.0
        if gain > 0:
            score += min(gain * 5, 0.5)
        if rel_sma > 0:
            score += min(rel_sma * 3, 0.3)
        score += up_bars * 0.2
        return min(score, 1.0)

    @staticmethod
    def _noise(prices):
        if len(prices) < 5:
            return 1.0
        x = np.arange(len(prices), dtype=float)
        _, _, r, _, _ = stats.linregress(x, prices)
        return 1.0 - r ** 2

    def _swing_lows(self, lows):
        n = self.swing_n
        idxs = []
        for i in range(n, len(lows) - n):
            window = lows[i - n: i + n + 1]
            if lows[i] == window.min():
                idxs.append(i)
        return idxs

    def detect(self, df: pd.DataFrame) -> List[Pattern]:
        atr = self.compute_atr(df)
        close = df["Close"].values
        high = df["High"].values
        low = df["Low"].values
        sl_idxs = self._swing_lows(low)

        if len(sl_idxs) < self.min_swing_lows:
            return []

        candidates: List[Pattern] = []

        for i in range(len(sl_idxs)):
            for j in range(i + self.min_swing_lows - 1, min(i + 7, len(sl_idxs))):
                group = sl_idxs[i: j + 1]
                span = group[-1] - group[0]
                if span < self.base_min_bars or span > self.base_max_bars:
                    continue

                lows_vals = [low[g] for g in group]
                if not all(lows_vals[k] < lows_vals[k + 1] for k in range(len(lows_vals) - 1)):
                    continue

                bs, be = group[0], group[-1]
                seg_h = high[bs: be + 1].max()
                seg_l = low[bs: be + 1].min()
                seg_close = close[bs: be + 1]
                cur_atr = atr.iloc[be]

                if pd.isna(cur_atr) or cur_atr <= 0:
                    continue

                rng_ratio = (seg_h - seg_l) / cur_atr
                norm_ratio = rng_ratio / np.sqrt(span / 10.0)
                if not (self.k1 <= norm_ratio <= self.k2):
                    continue

                t_start = max(0, bs - self.trend_lookback)
                ts = self._trend_strength(close[t_start: bs])
                if ts < self.k_t:
                    continue

                nz = self._noise(seg_close)
                if nz > self.k_n:
                    continue

                tr_base = (df["High"].iloc[bs:be+1] - df["Low"].iloc[bs:be+1]).values
                passed_contraction = False
                contraction = 1.0

                if len(tr_base) >= 6:
                    mid = len(tr_base) // 2
                    first_half = np.mean(tr_base[:mid])
                    second_half = np.mean(tr_base[mid:])
                    if first_half > 0:
                        contraction = second_half / first_half
                        if contraction <= self.atr_contraction_max:
                            passed_contraction = True

                if not passed_contraction:
                    t_start_trend = max(0, bs - self.trend_lookback)
                    if (bs - t_start_trend) >= 5:
                        tr_pre = (df["High"].iloc[t_start_trend:bs] - df["Low"].iloc[t_start_trend:bs]).values
                        avg_base = np.mean(tr_base)
                        avg_pre = np.mean(tr_pre)
                        if avg_pre > 0:
                            contraction = avg_base / avg_pre
                            if contraction <= self.atr_contraction_max:
                                passed_contraction = True

                if not passed_contraction:
                    continue

                threshold = seg_h + self.k_b * cur_atr
                search_end = min(be + 25, len(df))
                bo_idx = None
                for b in range(be + 1, search_end):
                    if close[b] > threshold:
                        bo_idx = b
                        break

                if bo_idx is None:
                    continue

                candidates.append(Pattern(
                    start_idx=bs, end_idx=be, breakout_idx=bo_idx,
                    base_high=seg_h, base_low=seg_l, breakout_price=close[bo_idx],
                    trend_strength=ts, noise=nz, atr_ratio=norm_ratio,
                    atr_contraction=contraction,
                    pivot_idxs=list(group),
                    pivot_lows=[float(low[g]) for g in group],
                ))

        candidates.sort(key=lambda p: p.trend_strength, reverse=True)
        keep: List[Pattern] = []
        for c in candidates:
            overlap = any(
                not (c.breakout_idx < k.start_idx or c.start_idx > k.breakout_idx)
                for k in keep
            )
            if not overlap:
                keep.append(c)
        keep.sort(key=lambda p: p.start_idx)
        return keep


# ── drawing + registration ──────────────────────────────────────────────
from patternscan._render import ln, mk, star
from patternscan.registry import Pattern as _RegPattern, register


def fit_arc(x0, xt, x1, y0, yt, y1):
    coeffs = np.polyfit(np.array([x0, xt, x1], float),
                        np.array([y0, yt, y1], float), 2)
    xd = np.arange(int(x0), int(x1) + 1)
    yd = np.polyval(coeffs, xd.astype(float))
    return [int(x) for x in xd], [float(y) for y in yd]


def build_arcs(df, p):
    highs, lows = df["High"].values, df["Low"].values
    piv = p.pivot_idxs
    peaks = [int(np.argmax(highs[p.start_idx:piv[0] + 1])) + p.start_idx
             if piv[0] > p.start_idx else p.start_idx]
    for k in range(len(piv) - 1):
        peaks.append(int(np.argmax(highs[piv[k]:piv[k + 1] + 1])) + piv[k])
    tail = min(p.breakout_idx, len(df) - 1)
    peaks.append(int(np.argmax(highs[piv[-1]:tail + 1])) + piv[-1]
                 if tail > piv[-1] else piv[-1])
    arcs = []
    for k in range(len(piv)):
        xt = piv[k]
        half = min(xt - peaks[k], peaks[k + 1] - xt)
        if half < 2:
            continue
        arcs.append(fit_arc(xt - half, xt, xt + half,
                            highs[xt - half], lows[xt], highs[xt + half]))
    return arcs


def _detect(df):
    return AscendingBaseDetector().detect(df)


def _draw(df, p):
    shapes = [ln([p.start_idx, p.breakout_idx], [p.base_high, p.base_high])]
    for xs, ys in build_arcs(df, p):
        shapes.append(ln(xs, ys))
    shapes.append(mk(p.pivot_idxs, p.pivot_lows, "triangle-up"))
    shapes.append(star(p.breakout_idx, float(df["Close"].iloc[p.breakout_idx])))
    return shapes


register(_RegPattern("ascending_base", "Ascending Base", "chart", "bull", "#4caf50",
                 _detect, _draw, lambda p: p.breakout_idx))
