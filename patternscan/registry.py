"""
Central pattern registry
=========================
Each pattern lives in its own module and registers itself here at import time.
Consumers (dashboard, report pages) just loop over the registry — adding a new
pattern means adding one file that calls ``register(...)``; nothing else changes.

A registered Pattern exposes a uniform interface:
  detect(df)          -> list of pattern objects/dicts
  draw(df, pattern)   -> list of "shapes" (see _render.py) for that one pattern
  entry_idx(pattern)  -> the breakout/breakdown bar index (or None)
"""

from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass
class Pattern:
    key: str
    name: str
    category: str            # "chart" | "candlestick"
    direction: str           # "bull" | "bear" | "both"
    color: str
    detect: Callable         # (df) -> list
    draw: Callable           # (df, pattern) -> list[shape]
    entry_idx: Callable      # (pattern) -> int | None


_REGISTRY: Dict[str, Pattern] = {}


def register(p: Pattern) -> Pattern:
    if p.key in _REGISTRY:
        raise ValueError(f"duplicate pattern key: {p.key}")
    _REGISTRY[p.key] = p
    return p


def get(key: str) -> Pattern:
    _ensure_loaded()
    return _REGISTRY[key]


def all_patterns() -> List[Pattern]:
    _ensure_loaded()
    return list(_REGISTRY.values())


def chart_patterns() -> List[Pattern]:
    return [p for p in all_patterns() if p.category == "chart"]


def candlestick_patterns() -> List[Pattern]:
    return [p for p in all_patterns() if p.category == "candlestick"]


_loaded = False


def _ensure_loaded():
    """Import the pattern modules so they self-register (done once)."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    import patternscan.patterns          # noqa: F401  (triggers chart registration)
    import patternscan.candlesticks      # noqa: F401  (triggers candlestick registration)
