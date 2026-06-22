"""
Candlestick registration
=========================
The 15 candlestick detectors stay grouped in candlestick_patterns.py; here each
is wrapped in the uniform registry interface so it shows up in the dashboard
filter alongside the chart patterns.
"""

from patternscan.candlestick_patterns import (
    ALL_CANDLESTICK_DETECTORS, CANDLESTICK_NAMES)
from patternscan._render import mk
from patternscan.registry import Pattern, register


SIGNAL = {
    "doji": "neutral",
    "hammer": "bullish", "inverted_hammer": "bullish",
    "shooting_star": "bearish", "hanging_man": "bearish",
    "bullish_engulfing": "bullish", "bearish_engulfing": "bearish",
    "morning_star": "bullish", "evening_star": "bearish",
    "three_white_soldiers": "bullish", "three_black_crows": "bearish",
    "piercing_line": "bullish", "dark_cloud_cover": "bearish",
    "bullish_harami": "bullish", "bearish_harami": "bearish",
}
COLOR = {"bullish": "#26a69a", "bearish": "#ef5350", "neutral": "#b0bec5"}
DIRECTION = {"bullish": "bull", "bearish": "bear", "neutral": "both"}
SYMBOL = {"bullish": "triangle-up", "bearish": "triangle-down", "neutral": "circle"}


def _make(detector, signal):
    def detect(df):
        return detector(df)["patterns"]

    def draw(df, p):
        sig = p.get("signal", signal)
        return [mk([p["idx"]], [p["price"]], SYMBOL.get(sig, "circle"))]

    def entry(p):
        return p["idx"]

    return detect, draw, entry


for _key, _detector in ALL_CANDLESTICK_DETECTORS.items():
    _sig = SIGNAL.get(_key, "neutral")
    _detect, _draw, _entry = _make(_detector, _sig)
    register(Pattern(_key, CANDLESTICK_NAMES[_key], "candlestick",
                     DIRECTION[_sig], COLOR[_sig], _detect, _draw, _entry))
