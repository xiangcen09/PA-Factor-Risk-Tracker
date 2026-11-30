"""Stress-replay math: returns over a historical period, and currency conversion of those returns."""

import pandas as pd


def price_on_or_before(prices: pd.Series, date: pd.Timestamp) -> float | None:
    """Last close on or before `date` (None if the series starts later)."""
    available = prices.dropna()
    available = available[available.index <= date]
    return None if available.empty else float(available.iloc[-1])


def period_return(prices: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    """Close-to-close return from `start` to `end`. None if the series didn't exist at `start`."""
    first, last = price_on_or_before(prices, start), price_on_or_before(prices, end)
    if first is None or last is None:
        return None
    return last / first - 1


def compounded(returns: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    """Compound per-period returns dated after `start` up to `end`. None if any day is missing."""
    window = returns[(returns.index > start) & (returns.index <= end)]
    if window.empty or window.isna().any():
        return None
    return float((1 + window).prod() - 1)


def to_base(usd_return: float, usd_to_base_move: float) -> float:
    """A USD return seen in the base currency: (1 + r_USD) x (1 + change in base-per-USD) - 1."""
    return (1 + usd_return) * (1 + usd_to_base_move) - 1
