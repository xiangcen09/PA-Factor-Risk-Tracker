"""Turn prices into the returns the regressions use: daily, weekly, and excess of risk-free."""

import pandas as pd


def daily_returns(closes: pd.Series) -> pd.Series:
    """Simple daily returns, measured between the series' own consecutive trading days.

    Missing days are skipped, not filled: if a TSX stock didn't trade on a Canadian holiday,
    the next day's return covers both days, which is the true move.
    """
    closes = closes.dropna()
    return (closes / closes.shift(1) - 1).iloc[1:]


def daily_returns_frame(closes: pd.DataFrame) -> pd.DataFrame:
    """daily_returns for every column, each on its own trading days."""
    return pd.concat({column: daily_returns(closes[column]) for column in closes.columns}, axis=1, sort=True)


def to_weekly(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Compound daily returns into Friday-ending weeks, each series over its own trading days.

    Weekly returns are more robust for non-US listings: a TSX holiday or a different close time
    no longer splits one move across two NYSE days.
    """
    weekly = (1 + returns).resample("W-FRI").prod(min_count=1) - 1
    return weekly


def excess_returns(returns: pd.DataFrame, risk_free: pd.Series) -> pd.DataFrame:
    """Asset return minus the risk-free rate on the same date. NaN where there is no RF value."""
    risk_free = risk_free.reindex(returns.index)
    return returns.sub(risk_free, axis=0)
