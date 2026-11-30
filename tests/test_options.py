"""Black-Scholes, implied volatility, intrinsic fallback, and delta-adjusted weights."""

import pandas as pd
import pytest

from src.data.positions import add_tickers
from src.models.exposures import compute_weights
from src.models.options import (black_scholes_delta, black_scholes_price, implied_vol, intrinsic_delta,
                                option_exposures)

TICKER_MAP = {"overrides": {}, "exchange_suffixes": {"TSE": ".TO"}}


def test_black_scholes_textbook_values():
    assert black_scholes_price(100, 100, 1.0, 0.05, 0.2, is_call=True) == pytest.approx(10.4506, abs=1e-4)
    assert black_scholes_price(100, 100, 1.0, 0.05, 0.2, is_call=False) == pytest.approx(5.5735, abs=1e-4)
    assert black_scholes_delta(100, 100, 1.0, 0.05, 0.2, is_call=True) == pytest.approx(0.6368, abs=1e-4)
    assert black_scholes_delta(100, 100, 1.0, 0.05, 0.2, is_call=False) == pytest.approx(0.6368 - 1, abs=1e-4)


def test_implied_vol_round_trip():
    price = black_scholes_price(250, 270, 0.4, 0.04, 0.35, is_call=False)
    assert implied_vol(price, 250, 270, 0.4, 0.04, is_call=False) == pytest.approx(0.35, abs=1e-6)


def test_price_below_intrinsic_has_no_implied_vol():
    # Call struck at 100 with the stock at 150 can't be worth 40 (intrinsic is ~50).
    assert implied_vol(40, 150, 100, 0.5, 0.04, is_call=True) is None
    assert implied_vol(5, 100, 100, 0.0, 0.04, is_call=True) is None  # expired


def test_intrinsic_delta():
    assert intrinsic_delta(150, 100, is_call=True) == 1.0
    assert intrinsic_delta(90, 100, is_call=True) == 0.0
    assert intrinsic_delta(90, 100, is_call=False) == -1.0


def option_positions():
    # Stock, an at-the-money call, a call whose price (40) is stale (below intrinsic 50), and cash.
    rows = pd.DataFrame({
        "symbol": ["AAPL", "AAPL 261218C00200000", "AAPL 261218C00150000", "CASH"],
        "exchange": ["NASDAQ", "NASDAQ", "NASDAQ", ""], "currency": ["USD", "USD", "USD", "CAD"],
        "quantity": [20, 2, 1, 1400], "asset_class": ["STK", "OPT", "OPT", "CASH"],
        "underlying": ["", "AAPL", "AAPL", ""], "multiplier": [1, 100, 100, 1],
        "strike": [None, 200, 150, None], "expiry": [None, "2026-12-18", "2026-12-18", None],
        "put_call": ["", "C", "C", ""], "mark_price": [None, 12.5, 40.0, None],
    })
    return add_tickers(rows, TICKER_MAP)


def test_option_exposures_flag_the_intrinsic_fallback():
    positions = option_positions()
    table = option_exposures(positions[positions["is_option"]], {"AAPL": 200.0}, 0.04, pd.Timestamp("2026-11-28"))
    at_the_money, stale = table.iloc[0], table.iloc[1]
    assert at_the_money["delta_source"] == "implied vol"
    assert 0.4 < at_the_money["delta"] < 0.7
    assert at_the_money["equivalent_shares"] == pytest.approx(at_the_money["delta"] * 200)
    assert stale["delta_source"].startswith("intrinsic")     # 40 < intrinsic 50: no implied vol
    assert stale["delta"] == 1.0 and stale["equivalent_shares"] == 100


def test_options_add_delta_exposure_to_the_underlying_and_premium_to_nlv():
    positions = option_positions()
    shares = pd.Series({1: 110.0, 2: 100.0})  # equivalent shares per option row
    weights = compute_weights(positions, {"AAPL": 200.0}, {"USD": 1.0, "CAD": 1.4}, "CAD", shares)
    # NLV (CAD): stock 20*200*1.4 = 5600; premiums (2*100*12.5 + 1*100*40)*1.4 = 9100; cash 1400.
    nlv = 5600 + 9100 + 1400
    assert weights["market_value"].sum() == pytest.approx(nlv)
    assert list(weights.index) == ["AAPL", "CASH_CAD"]  # options folded into their underlying
    # Exposure: (20 + 110 + 100) shares x 200 x 1.4
    assert weights.loc["AAPL", "exposure_value"] == pytest.approx(230 * 200 * 1.4)
    assert weights.loc["AAPL", "weight"] == pytest.approx(230 * 200 * 1.4 / nlv)
