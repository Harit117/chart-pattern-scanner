"""
Candlestick Pattern Detectors (Detection Only)
===============================================
15 single- and multi-bar candlestick patterns.
Each detector returns a dict with 'detected' and 'patterns' list.
Every pattern has: type, idx, price (for marker), signal ('bullish'/'bearish').
"""

import numpy as np
import pandas as pd
from typing import List, Optional
import warnings

warnings.filterwarnings("ignore")


def _body(o, c):
    return abs(c - o)


def _upper_shadow(h, o, c):
    return h - max(o, c)


def _lower_shadow(l, o, c):
    return min(o, c) - l


def _is_bullish(o, c):
    return c > o


def _is_bearish(o, c):
    return c < o


def _compute_atr(df, period=14):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()],
                   axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


# ─────────────────────────────────────────────
# 1. Doji
# ─────────────────────────────────────────────
def detect_doji(df, body_pct=0.05):
    """Body is very small relative to total range."""
    results = []
    h, l, o, c = df["High"].values, df["Low"].values, df["Open"].values, df["Close"].values
    for i in range(len(df)):
        rng = h[i] - l[i]
        if rng <= 0:
            continue
        if _body(o[i], c[i]) / rng <= body_pct:
            results.append({
                "type": "doji", "idx": i,
                "price": h[i], "signal": "neutral",
                "label": "Doji",
            })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 2. Hammer (bullish)
# ─────────────────────────────────────────────
def detect_hammer(df):
    """Small body at top, long lower shadow (≥2× body), tiny upper shadow.
    Appears after a decline → bullish reversal."""
    results = []
    h, l, o, c = df["High"].values, df["Low"].values, df["Open"].values, df["Close"].values
    for i in range(5, len(df)):
        body = _body(o[i], c[i])
        ls = _lower_shadow(l[i], o[i], c[i])
        us = _upper_shadow(h[i], o[i], c[i])
        rng = h[i] - l[i]
        if rng <= 0 or body <= 0:
            continue
        if ls >= 2.0 * body and us <= 0.3 * body:
            # Check prior downtrend (close declining over last 5 bars)
            if c[i] < c[i - 5]:
                continue  # not after decline — skip
            # Actually, hammer appears after decline
            if c[i - 1] < c[i - 3]:  # recent decline
                results.append({
                    "type": "hammer", "idx": i,
                    "price": l[i], "signal": "bullish",
                    "label": "Hammer",
                })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 3. Inverted Hammer (bullish)
# ─────────────────────────────────────────────
def detect_inverted_hammer(df):
    """Small body at bottom, long upper shadow (≥2× body), tiny lower shadow.
    Appears after decline."""
    results = []
    h, l, o, c = df["High"].values, df["Low"].values, df["Open"].values, df["Close"].values
    for i in range(5, len(df)):
        body = _body(o[i], c[i])
        ls = _lower_shadow(l[i], o[i], c[i])
        us = _upper_shadow(h[i], o[i], c[i])
        if body <= 0:
            continue
        if us >= 2.0 * body and ls <= 0.3 * body:
            if c[i - 1] < c[i - 3]:
                results.append({
                    "type": "inverted_hammer", "idx": i,
                    "price": h[i], "signal": "bullish",
                    "label": "Inv Hammer",
                })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 4. Shooting Star (bearish)
# ─────────────────────────────────────────────
def detect_shooting_star(df):
    """Small body at bottom, long upper shadow (≥2× body), tiny lower shadow.
    Appears after an advance."""
    results = []
    h, l, o, c = df["High"].values, df["Low"].values, df["Open"].values, df["Close"].values
    for i in range(5, len(df)):
        body = _body(o[i], c[i])
        ls = _lower_shadow(l[i], o[i], c[i])
        us = _upper_shadow(h[i], o[i], c[i])
        if body <= 0:
            continue
        if us >= 2.0 * body and ls <= 0.3 * body:
            if c[i - 1] > c[i - 3]:  # prior uptrend
                results.append({
                    "type": "shooting_star", "idx": i,
                    "price": h[i], "signal": "bearish",
                    "label": "Shooting Star",
                })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 5. Hanging Man (bearish)
# ─────────────────────────────────────────────
def detect_hanging_man(df):
    """Same shape as hammer but after an uptrend → bearish."""
    results = []
    h, l, o, c = df["High"].values, df["Low"].values, df["Open"].values, df["Close"].values
    for i in range(5, len(df)):
        body = _body(o[i], c[i])
        ls = _lower_shadow(l[i], o[i], c[i])
        us = _upper_shadow(h[i], o[i], c[i])
        if body <= 0:
            continue
        if ls >= 2.0 * body and us <= 0.3 * body:
            if c[i - 1] > c[i - 3]:  # prior uptrend
                results.append({
                    "type": "hanging_man", "idx": i,
                    "price": l[i], "signal": "bearish",
                    "label": "Hanging Man",
                })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 6. Bullish Engulfing
# ─────────────────────────────────────────────
def detect_bullish_engulfing(df):
    """Bearish candle followed by larger bullish candle that engulfs it."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    for i in range(1, len(df)):
        if _is_bearish(o[i - 1], c[i - 1]) and _is_bullish(o[i], c[i]):
            if o[i] <= c[i - 1] and c[i] >= o[i - 1]:
                if _body(o[i], c[i]) > _body(o[i - 1], c[i - 1]):
                    results.append({
                        "type": "bullish_engulfing", "idx": i,
                        "price": l[i], "signal": "bullish",
                        "label": "Bull Engulf",
                    })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 7. Bearish Engulfing
# ─────────────────────────────────────────────
def detect_bearish_engulfing(df):
    """Bullish candle followed by larger bearish candle that engulfs it."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    for i in range(1, len(df)):
        if _is_bullish(o[i - 1], c[i - 1]) and _is_bearish(o[i], c[i]):
            if o[i] >= c[i - 1] and c[i] <= o[i - 1]:
                if _body(o[i], c[i]) > _body(o[i - 1], c[i - 1]):
                    results.append({
                        "type": "bearish_engulfing", "idx": i,
                        "price": h[i], "signal": "bearish",
                        "label": "Bear Engulf",
                    })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 8. Morning Star (bullish, 3-bar)
# ─────────────────────────────────────────────
def detect_morning_star(df):
    """Bar1: large bearish. Bar2: small body (star). Bar3: large bullish
    closing above midpoint of bar1."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    atr = _compute_atr(df).values
    for i in range(2, len(df)):
        b1 = _body(o[i - 2], c[i - 2])
        b2 = _body(o[i - 1], c[i - 1])
        b3 = _body(o[i], c[i])
        if atr[i] <= 0:
            continue
        if (_is_bearish(o[i - 2], c[i - 2]) and
                b1 > 0.5 * atr[i] and
                b2 < 0.3 * atr[i] and
                _is_bullish(o[i], c[i]) and
                b3 > 0.5 * atr[i] and
                c[i] > (o[i - 2] + c[i - 2]) / 2):
            results.append({
                "type": "morning_star", "idx": i - 1,
                "price": l[i - 1], "signal": "bullish",
                "label": "Morning Star",
            })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 9. Evening Star (bearish, 3-bar)
# ─────────────────────────────────────────────
def detect_evening_star(df):
    """Bar1: large bullish. Bar2: small body (star). Bar3: large bearish
    closing below midpoint of bar1."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    atr = _compute_atr(df).values
    for i in range(2, len(df)):
        b1 = _body(o[i - 2], c[i - 2])
        b2 = _body(o[i - 1], c[i - 1])
        b3 = _body(o[i], c[i])
        if atr[i] <= 0:
            continue
        if (_is_bullish(o[i - 2], c[i - 2]) and
                b1 > 0.5 * atr[i] and
                b2 < 0.3 * atr[i] and
                _is_bearish(o[i], c[i]) and
                b3 > 0.5 * atr[i] and
                c[i] < (o[i - 2] + c[i - 2]) / 2):
            results.append({
                "type": "evening_star", "idx": i - 1,
                "price": h[i - 1], "signal": "bearish",
                "label": "Evening Star",
            })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 10. Three White Soldiers (bullish)
# ─────────────────────────────────────────────
def detect_three_white_soldiers(df):
    """Three consecutive bullish candles, each opening within prior body
    and closing higher."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    for i in range(2, len(df)):
        if (_is_bullish(o[i - 2], c[i - 2]) and
                _is_bullish(o[i - 1], c[i - 1]) and
                _is_bullish(o[i], c[i])):
            if (c[i - 1] > c[i - 2] and c[i] > c[i - 1] and
                    o[i - 1] > o[i - 2] and o[i] > o[i - 1]):
                # Each opens within prior body
                if (o[i - 1] <= c[i - 2] and o[i - 1] >= o[i - 2] and
                        o[i] <= c[i - 1] and o[i] >= o[i - 1]):
                    results.append({
                        "type": "three_white_soldiers", "idx": i - 1,
                        "price": l[i - 2], "signal": "bullish",
                        "label": "3 White Soldiers",
                    })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 11. Three Black Crows (bearish)
# ─────────────────────────────────────────────
def detect_three_black_crows(df):
    """Three consecutive bearish candles, each opening within prior body
    and closing lower."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    for i in range(2, len(df)):
        if (_is_bearish(o[i - 2], c[i - 2]) and
                _is_bearish(o[i - 1], c[i - 1]) and
                _is_bearish(o[i], c[i])):
            if (c[i - 1] < c[i - 2] and c[i] < c[i - 1] and
                    o[i - 1] < o[i - 2] and o[i] < o[i - 1]):
                if (o[i - 1] >= c[i - 2] and o[i - 1] <= o[i - 2] and
                        o[i] >= c[i - 1] and o[i] <= o[i - 1]):
                    results.append({
                        "type": "three_black_crows", "idx": i - 1,
                        "price": h[i - 2], "signal": "bearish",
                        "label": "3 Black Crows",
                    })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 12. Piercing Line (bullish, 2-bar)
# ─────────────────────────────────────────────
def detect_piercing_line(df):
    """Bar1: bearish. Bar2: bullish, opens below bar1 low, closes above
    bar1 midpoint."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    for i in range(1, len(df)):
        if _is_bearish(o[i - 1], c[i - 1]) and _is_bullish(o[i], c[i]):
            mid = (o[i - 1] + c[i - 1]) / 2
            if o[i] < l[i - 1] and c[i] > mid and c[i] < o[i - 1]:
                results.append({
                    "type": "piercing_line", "idx": i,
                    "price": l[i], "signal": "bullish",
                    "label": "Piercing",
                })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 13. Dark Cloud Cover (bearish, 2-bar)
# ─────────────────────────────────────────────
def detect_dark_cloud_cover(df):
    """Bar1: bullish. Bar2: bearish, opens above bar1 high, closes below
    bar1 midpoint."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    for i in range(1, len(df)):
        if _is_bullish(o[i - 1], c[i - 1]) and _is_bearish(o[i], c[i]):
            mid = (o[i - 1] + c[i - 1]) / 2
            if o[i] > h[i - 1] and c[i] < mid and c[i] > o[i - 1]:
                results.append({
                    "type": "dark_cloud_cover", "idx": i,
                    "price": h[i], "signal": "bearish",
                    "label": "Dark Cloud",
                })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 14. Bullish Harami
# ─────────────────────────────────────────────
def detect_bullish_harami(df):
    """Large bearish candle followed by small bullish candle contained
    within the prior body."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    atr = _compute_atr(df).values
    for i in range(1, len(df)):
        if atr[i] <= 0:
            continue
        b_prev = _body(o[i - 1], c[i - 1])
        b_curr = _body(o[i], c[i])
        if (_is_bearish(o[i - 1], c[i - 1]) and
                _is_bullish(o[i], c[i]) and
                b_prev > 0.5 * atr[i] and
                b_curr < 0.5 * b_prev and
                o[i] >= c[i - 1] and c[i] <= o[i - 1]):
            results.append({
                "type": "bullish_harami", "idx": i,
                "price": l[i], "signal": "bullish",
                "label": "Bull Harami",
            })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# 15. Bearish Harami
# ─────────────────────────────────────────────
def detect_bearish_harami(df):
    """Large bullish candle followed by small bearish candle contained
    within the prior body."""
    results = []
    o, c = df["Open"].values, df["Close"].values
    h, l = df["High"].values, df["Low"].values
    atr = _compute_atr(df).values
    for i in range(1, len(df)):
        if atr[i] <= 0:
            continue
        b_prev = _body(o[i - 1], c[i - 1])
        b_curr = _body(o[i], c[i])
        if (_is_bullish(o[i - 1], c[i - 1]) and
                _is_bearish(o[i], c[i]) and
                b_prev > 0.5 * atr[i] and
                b_curr < 0.5 * b_prev and
                o[i] <= c[i - 1] and c[i] >= o[i - 1]):
            results.append({
                "type": "bearish_harami", "idx": i,
                "price": h[i], "signal": "bearish",
                "label": "Bear Harami",
            })
    return {"detected": len(results) > 0, "patterns": results}


# ─────────────────────────────────────────────
# Master runner — run all or a specific pattern
# ─────────────────────────────────────────────

ALL_CANDLESTICK_DETECTORS = {
    "doji":                 detect_doji,
    "hammer":               detect_hammer,
    "inverted_hammer":      detect_inverted_hammer,
    "shooting_star":        detect_shooting_star,
    "hanging_man":          detect_hanging_man,
    "bullish_engulfing":    detect_bullish_engulfing,
    "bearish_engulfing":    detect_bearish_engulfing,
    "morning_star":         detect_morning_star,
    "evening_star":         detect_evening_star,
    "three_white_soldiers": detect_three_white_soldiers,
    "three_black_crows":    detect_three_black_crows,
    "piercing_line":        detect_piercing_line,
    "dark_cloud_cover":     detect_dark_cloud_cover,
    "bullish_harami":       detect_bullish_harami,
    "bearish_harami":       detect_bearish_harami,
}

CANDLESTICK_NAMES = {
    "doji":                 "Doji",
    "hammer":               "Hammer",
    "inverted_hammer":      "Inverted Hammer",
    "shooting_star":        "Shooting Star",
    "hanging_man":          "Hanging Man",
    "bullish_engulfing":    "Bullish Engulfing",
    "bearish_engulfing":    "Bearish Engulfing",
    "morning_star":         "Morning Star",
    "evening_star":         "Evening Star",
    "three_white_soldiers": "Three White Soldiers",
    "three_black_crows":    "Three Black Crows",
    "piercing_line":        "Piercing Line",
    "dark_cloud_cover":     "Dark Cloud Cover",
    "bullish_harami":       "Bullish Harami",
    "bearish_harami":       "Bearish Harami",
}


def detect_candlestick_pattern(df: pd.DataFrame, pattern_key: str) -> dict:
    """Run a single candlestick pattern detector by key."""
    detector = ALL_CANDLESTICK_DETECTORS.get(pattern_key)
    if detector is None:
        return {"detected": False, "patterns": []}
    return detector(df)


def detect_all_candlestick_patterns(df: pd.DataFrame) -> dict:
    """Run all 15 detectors and merge results."""
    all_patterns = []
    for key, detector in ALL_CANDLESTICK_DETECTORS.items():
        result = detector(df)
        all_patterns.extend(result["patterns"])
    return {"detected": len(all_patterns) > 0, "patterns": all_patterns}
