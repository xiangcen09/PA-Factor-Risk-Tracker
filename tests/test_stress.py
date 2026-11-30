"""Stress-replay math, plus a real-data replay of the COVID crash for a SPY-only portfolio."""

import pandas as pd
import pytest

from src.data.positions import add_tickers
from src.models.stress import compounded, period_return, price_on_or_before, to_base

DATES = pd.to_datetime(["2020-02-18", "2020-02-19", "2020-02-20", "2020-03-23", "2020-03-24"])
PRICES = pd.Series([99.0, 100.0, 98.0, 66.0, 70.0], index=DATES)


def test_period_return_is_close_to_close():
    assert period_return(PRICES, pd.Timestamp("2020-02-19"), pd.Timestamp("2020-03-23")) == pytest.approx(-0.34)


def test_non_trading_date_uses_last_close_before_it():
    # Feb 22 2020 was a Saturday: use the Feb 20 close.
    assert price_on_or_before(PRICES, pd.Timestamp("2020-02-22")) == 98.0


def test_series_that_did_not_exist_yet_returns_none():
    late = PRICES[PRICES.index >= "2020-03-01"]
    assert period_return(late, pd.Timestamp("2020-02-19"), pd.Timestamp("2020-03-23")) is None


def test_compounded_daily_returns():
    returns = pd.Series([0.01, -0.02, 0.03], index=pd.bdate_range("2020-02-20", periods=3))
    assert compounded(returns, pd.Timestamp("2020-02-19"), pd.Timestamp("2020-02-24")) == pytest.approx(
        1.01 * 0.98 * 1.03 - 1)
    gappy = returns.copy()
    gappy.iloc[1] = float("nan")
    assert compounded(gappy, pd.Timestamp("2020-02-19"), pd.Timestamp("2020-02-24")) is None


def test_usd_return_seen_in_cad():
    # Stock -30% in USD while USD rises 10% vs CAD: a CAD investor loses only 23%.
    assert to_base(-0.30, 0.10) == pytest.approx(-0.23)


@pytest.mark.network
def test_covid_replay_for_spy_only_portfolio():
    from src.config import load_ticker_map
    from src.models.analysis import analyze_portfolio
    from src.models.risk_report import run_stress_tests

    positions = add_tickers(pd.DataFrame({"symbol": ["SPY"], "exchange": ["ARCA"], "currency": ["USD"],
                                          "quantity": [100]}), load_ticker_map())
    covid = next(s for s in run_stress_tests(analyze_portfolio(positions=positions)) if s.key == "covid_2020")
    assert -0.36 < covid.actual_usd < -0.31          # SPY total return Feb 19 -> Mar 23, 2020: about -34%
    assert covid.actual_base > covid.actual_usd      # USD rallied vs CAD: less painful in CAD
    assert covid.implied_usd == pytest.approx(covid.actual_usd, abs=0.05)  # factors explain SPY well
