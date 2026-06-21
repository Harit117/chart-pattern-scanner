"""
Data Fetcher — yfinance wrapper with interval/period mapping
=============================================================
Handles the constraints of yfinance intraday data:
  - 1m: max 7 days
  - 2m–90m, 1h: max 60 days
  - 1d+: full history

Each "interval choice" maps to a yfinance interval + a sensible default
period that respects these limits.
"""

import yfinance as yf
import pandas as pd

# ─────────────────────────────────────────────
# Interval definitions
# ─────────────────────────────────────────────
# key → (yf_interval, yf_period, display_label)
# The period is the max sensible window for that interval.

INTERVAL_MAP = {
    # Intraday
    "15m":  ("15m", "5d",   "15 Minute"),
    "30m":  ("30m", "5d",   "30 Minute"),
    "1h":   ("1h",  "30d",  "1 Hour"),
    "2h":   ("2h",  "30d",  "2 Hour"),
    # Daily+
    "1d":   ("1d",  "1y",   "Daily"),
    "1wk":  ("1wk", "2y",   "Weekly"),
    "1mo":  ("1mo", "5y",   "Monthly"),
}

# Separate period overrides — user can pick a longer/shorter window
# for daily+ intervals
PERIOD_MAP = {
    "1mo":  ("1mo",  "1 Month"),
    "3mo":  ("3mo",  "3 Months"),
    "6mo":  ("6mo",  "6 Months"),
    "1y":   ("1y",   "1 Year"),
    "2y":   ("2y",   "2 Years"),
    "5y":   ("5y",   "5 Years"),
    "max":  ("max",  "Max"),
}


def get_interval_choices():
    """Return list of (value, label) for the interval dropdown."""
    return [(k, v[2]) for k, v in INTERVAL_MAP.items()]


def get_period_choices():
    """Return list of (value, label) for the period dropdown."""
    return [(k, v[1]) for k, v in PERIOD_MAP.items()]


def fetch_stock_data(ticker: str, interval: str = "1d",
                     period: str = "1y") -> pd.DataFrame:
    """Fetch OHLCV data using yfinance.

    For intraday intervals, the period is auto-clamped to yfinance limits.
    For daily+ intervals, the user-selected period is used.

    Returns a reset-indexed DataFrame with Date, Open, High, Low, Close, Volume.
    """
    iv_info = INTERVAL_MAP.get(interval)
    if iv_info is None:
        iv_info = ("1d", "1y", "Daily")

    yf_interval = iv_info[0]
    default_period = iv_info[1]

    # For intraday intervals, force the period to the default
    # (yfinance will reject anything longer)
    is_intraday = yf_interval in ("1m", "2m", "5m", "15m", "30m",
                                   "60m", "90m", "1h", "2h")
    if is_intraday:
        yf_period = default_period
    else:
        # Daily+ → use user-selected period
        yf_period = period

    stock = yf.Ticker(ticker)
    data = stock.history(period=yf_period, interval=yf_interval)

    if data.empty:
        return pd.DataFrame()

    df = data.copy()

    # yfinance sometimes returns MultiIndex columns for single tickers
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.reset_index(inplace=True)

    # Normalize the datetime column name
    # (yfinance uses "Date" for daily, "Datetime" for intraday)
    if "Datetime" in df.columns:
        df.rename(columns={"Datetime": "Date"}, inplace=True)

    return df
