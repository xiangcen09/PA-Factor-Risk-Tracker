"""Tests for return preparation: daily returns, weekly compounding, excess returns."""

import pandas as pd
import pytest

from src.data.returns import daily_returns, excess_returns, to_weekly


def test_daily_returns_use_own_trading_days():
    closes = pd.Series([100.0, None, 110.0], index=pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]))
    returns = daily_returns(closes)
    # The missing day is skipped: one 10% move from Jan 5 to Jan 7, not two broken returns.
    assert list(returns.index) == [pd.Timestamp("2026-01-07")]
    assert returns.iloc[0] == pytest.approx(0.10)


def test_weekly_returns_compound_daily_returns():
    # Mon-Fri of one week, then Monday of the next.
    dates = pd.date_range("2026-01-05", periods=6, freq="B")
    daily = pd.Series([0.01, 0.02, 0.0, 0.0, 0.0, 0.05], index=dates)
    weekly = to_weekly(daily)
    assert weekly.iloc[0] == pytest.approx(1.01 * 1.02 - 1)
    assert weekly.index[0] == pd.Timestamp("2026-01-09")  # labeled by the week's Friday
    assert weekly.iloc[1] == pytest.approx(0.05)


def test_weekly_uses_each_series_own_days():
    # A Canadian holiday on Wednesday: the TSX series just has one fewer day that week.
    dates = pd.date_range("2026-01-05", periods=5, freq="B")
    frame = pd.DataFrame({"US": [0.01] * 5, "TSX": [0.01, 0.01, None, 0.02, 0.01]}, index=dates)
    weekly = to_weekly(frame)
    assert weekly.loc["2026-01-09", "US"] == pytest.approx(1.01 ** 5 - 1)
    assert weekly.loc["2026-01-09", "TSX"] == pytest.approx(1.01 ** 3 * 1.02 - 1)


def test_excess_returns_subtract_risk_free_by_date():
    dates = pd.to_datetime(["2026-01-05", "2026-01-06"])
    returns = pd.DataFrame({"A": [0.01, 0.02]}, index=dates)
    risk_free = pd.Series([0.0001], index=dates[:1])
    excess = excess_returns(returns, risk_free)
    assert excess.loc["2026-01-05", "A"] == pytest.approx(0.0099)
    assert pd.isna(excess.loc["2026-01-06", "A"])  # no risk-free rate that day -> unusable
