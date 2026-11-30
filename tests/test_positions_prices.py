"""Tests for ticker mapping, the positions CSV loader, and USD price conversion."""

import pandas as pd
import pytest

from src.data import prices
from src.data.positions import load_positions_csv
from src.data.tickers import price_ticker

TICKER_MAP = {
    "overrides": {"WEIRD": "WEIRD-X.TO"},
    "exchange_suffixes": {"TSE": ".TO", "VENTURE": ".V"},
}


# ── Ticker mapping ──────────────────────────────────────────────────────────
def test_us_symbol_is_unchanged():
    assert price_ticker("AAPL", "NASDAQ", TICKER_MAP) == "AAPL"


def test_toronto_listing_gets_suffix():
    assert price_ticker("RY", "TSE", TICKER_MAP) == "RY.TO"


def test_share_class_dot_and_space_become_dash():
    assert price_ticker("RCI.B", "TSE", TICKER_MAP) == "RCI-B.TO"
    assert price_ticker("BRK B", "NYSE", TICKER_MAP) == "BRK-B"


def test_symbol_that_already_has_the_suffix_is_not_doubled():
    tokyo = {"exchange_suffixes": {"TSEJ": ".T", "SFB": ".ST"}}
    assert price_ticker("7203.T", "TSEJ", tokyo) == "7203.T"
    assert price_ticker("7203", "TSEJ", tokyo) == "7203.T"
    assert price_ticker("ERIC B", "SFB", tokyo) == "ERIC-B.ST"


def test_override_wins():
    assert price_ticker("WEIRD", "TSE", TICKER_MAP) == "WEIRD-X.TO"


# ── Positions CSV ───────────────────────────────────────────────────────────
def test_load_positions_csv(tmp_path):
    csv = tmp_path / "positions.csv"
    csv.write_text("symbol,exchange,currency,quantity\nAAPL,NASDAQ,USD,10\nry,tse,cad,-5\nCASH,,CAD,1500\n")
    positions = load_positions_csv(csv)
    assert list(positions["ticker"][:2]) == ["AAPL", "RY.TO"]
    assert pd.isna(positions.loc[2, "ticker"])  # cash has no price ticker
    assert list(positions["is_cash"]) == [False, False, True]
    assert positions.loc[1, "quantity"] == -5  # a short stays negative


def test_missing_positions_file_says_what_to_do(tmp_path):
    with pytest.raises(ValueError, match="positions.example.csv"):
        load_positions_csv(tmp_path / "positions.csv")


def test_missing_column_is_an_error(tmp_path):
    csv = tmp_path / "positions.csv"
    csv.write_text("symbol,currency,quantity\nAAPL,USD,10\n")
    with pytest.raises(ValueError, match="exchange"):
        load_positions_csv(csv)


# ── FX conversion ───────────────────────────────────────────────────────────
def test_flat_stock_loses_when_cad_weakens():
    # Stock flat at C$100; CAD weakens 10% (1.25 -> 1.375 CAD per USD).
    dates = pd.to_datetime(["2026-01-05", "2026-01-06"])
    local = pd.Series([100.0, 100.0], index=dates)
    fx = pd.Series([1.25, 1.375], index=dates)
    usd = prices.to_usd_prices(local, fx)
    assert usd.iloc[0] == pytest.approx(80.0)
    assert usd.pct_change().iloc[1] == pytest.approx(1.25 / 1.375 - 1)  # about -9.1%


def test_missing_fx_day_uses_last_rate():
    # A Canadian holiday is irrelevant here; the case is an FX gap on a stock trading day.
    local = pd.Series([100.0, 110.0], index=pd.to_datetime(["2026-01-05", "2026-01-06"]))
    fx = pd.Series([1.25], index=pd.to_datetime(["2026-01-05"]))
    usd = prices.to_usd_prices(local, fx)
    assert usd.iloc[1] == pytest.approx(110.0 / 1.25)


def test_failed_tickers_are_reported_not_dropped_silently(monkeypatch):
    def fake_history(ticker, refresh=False):
        if ticker == "BAD":
            raise ValueError("no data")
        return pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-01-05", "2026-01-06"]), name=ticker)

    monkeypatch.setattr(prices, "get_close_history", fake_history)
    closes, failed = prices.get_closes(["GOOD", "BAD"])
    assert list(closes.columns) == ["GOOD"]
    assert "BAD" in failed


def test_fx_values_move_back_to_the_session_they_close():
    # Yahoo labels the value at Friday's close with Monday's date.
    labeled = pd.Series([1.40, 1.41, 1.42], index=pd.to_datetime(["2026-11-26", "2026-11-27", "2026-11-30"]))
    aligned = prices.align_fx_to_session(labeled)
    assert aligned.loc["2026-11-27"] == 1.42
    assert aligned.index.max() == pd.Timestamp("2026-11-27")
    assert prices.is_fx_ticker("CAD=X") and not prices.is_fx_ticker("RY.TO")


# ── Real data ───────────────────────────────────────────────────────────────
@pytest.mark.network
def test_fx_dates_line_up_with_a_usd_priced_cad_fund():
    from src.data.returns import daily_returns
    fxc = daily_returns(prices.get_close_history("FXC"))       # tracks USD per CAD
    cad = daily_returns(prices.get_close_history("CAD=X"))     # CAD per USD
    both = pd.concat([fxc, cad], axis=1, sort=True).dropna().tail(250)
    assert both.iloc[:, 0].corr(-both.iloc[:, 1]) > 0.8


@pytest.mark.network
def test_listing_currencies_and_london_pence():
    assert prices.listing_currency("SHOP.TO") == ("CAD", 1.0)
    assert prices.listing_currency("HSBA.L") == ("GBP", 100.0)   # quoted in pence: divide by 100
    with pytest.raises(ValueError):
        prices.get_quote_currency("NOPE123XYZ")


@pytest.mark.network
def test_toronto_listing_in_usd_matches_its_nyse_listing():
    # Royal Bank trades in Toronto (CAD) and New York (USD): converting one must reproduce the other.
    from src.data.returns import daily_returns
    toronto = daily_returns(prices.to_usd_prices(prices.get_close_history("RY.TO"), prices.get_fx_per_usd("CAD")))
    new_york = daily_returns(prices.get_close_history("RY"))
    both = pd.concat([toronto, new_york], axis=1, sort=True).dropna().tail(250)
    assert both.iloc[:, 0].corr(both.iloc[:, 1]) > 0.95
@pytest.mark.network
def test_real_cad_rate_is_cad_per_usd():
    rate = prices.get_fx_per_usd("CAD")
    # CAD per USD has been between 1.2 and 1.5 for years; USD per CAD would be ~0.7.
    assert 1.1 < rate.iloc[-1] < 1.7


@pytest.mark.network
def test_real_toronto_listing_downloads():
    closes = prices.get_close_history("RY.TO")
    assert len(closes) > 1000
