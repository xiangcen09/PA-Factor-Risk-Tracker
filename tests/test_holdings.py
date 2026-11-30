"""Manual holdings: % weights or dollar values -> share quantities, with the FX toggle."""

import pandas as pd
import pytest

from src.data import holdings as holdings_module
from src.data.holdings import Holdings, load_holdings, parse_pasted, resolve, save_holdings
from src.data.positions import add_tickers, load_positions
from src.models.exposures import compute_weights

# Made-up market: AAPL $200, SHOP.TO C$100, HSBA.L £12.50; 1.4 CAD and 0.8 GBP per USD.
QUOTES = {"AAPL": ("USD", 200.0), "SHOP.TO": ("CAD", 100.0), "HSBA.L": ("GBP", 12.5)}
UNITS_PER_USD = {"USD": 1.0, "CAD": 1.4, "GBP": 0.8}


def quote(ticker):
    if ticker not in QUOTES:
        raise ValueError("Yahoo has no quote")
    return QUOTES[ticker]


def run(input_type, rows, value_currency="listing", notional=100_000):
    frame = pd.DataFrame(rows, columns=["ticker", "amount", "currency"])
    return resolve(Holdings(input_type, value_currency, notional, frame), "CAD", quote, UNITS_PER_USD.get)


def shares(resolved, ticker):
    return resolved.positions.set_index("symbol").loc[ticker, "quantity"]


# ── Weights ──────────────────────────────────────────────────────────────────
def test_weights_become_shares_and_remainder_is_cash():
    resolved = run("weights", [("AAPL", 50, ""), ("SHOP.TO", 30, "")])
    assert shares(resolved, "AAPL") == pytest.approx(50_000 / 1.4 / 200)   # C$50k -> US$35,714 -> 178.6 sh
    assert shares(resolved, "SHOP.TO") == pytest.approx(300)                # C$30k / C$100
    assert resolved.cash_remainder_weight == pytest.approx(20)
    assert shares(resolved, "CASH") == pytest.approx(20_000)                # 20% left as CAD cash
    assert resolved.total_value == pytest.approx(100_000)


def test_weights_over_100_percent_are_leverage():
    resolved = run("weights", [("AAPL", 80, ""), ("SHOP.TO", 40, "")])
    assert resolved.cash_remainder_weight == pytest.approx(-20)
    assert shares(resolved, "CASH") == pytest.approx(-20_000)


def test_weights_round_trip_through_the_portfolio_weights():
    resolved = run("weights", [("AAPL", 50, ""), ("SHOP.TO", 30, ""), ("CASH", 5, "USD")])
    positions = add_tickers(resolved.positions, {"overrides": {}, "exchange_suffixes": {}})
    prices = {ticker: price for ticker, (_, price) in QUOTES.items()}
    weights = compute_weights(positions, prices, UNITS_PER_USD, "CAD")["weight"]
    assert weights["AAPL"] == pytest.approx(0.50)
    assert weights["SHOP.TO"] == pytest.approx(0.30)
    assert weights["CASH_USD"] == pytest.approx(0.05)
    assert weights["CASH_CAD"] == pytest.approx(0.15)


# ── Dollar values and the FX toggle ──────────────────────────────────────────
def test_values_in_each_holdings_own_currency():
    resolved = run("values", [("AAPL", 10_000, ""), ("SHOP.TO", 5_000, "")], value_currency="listing")
    assert shares(resolved, "AAPL") == pytest.approx(50)       # US$10,000 / $200
    assert shares(resolved, "SHOP.TO") == pytest.approx(50)    # C$5,000 / C$100


def test_values_entered_in_cad_are_converted_at_todays_rate():
    resolved = run("values", [("AAPL", 14_000, "")], value_currency="CAD")
    assert shares(resolved, "AAPL") == pytest.approx(50)       # C$14,000 = US$10,000 -> 50 shares


def test_a_rows_currency_overrides_the_toggle():
    resolved = run("values", [("AAPL", 10_000, "USD"), ("HSBA.L", 1_000, "GBP")], value_currency="CAD")
    assert shares(resolved, "AAPL") == pytest.approx(50)
    assert shares(resolved, "HSBA.L") == pytest.approx(80)      # £1,000 / £12.50


def test_cash_and_shorts_in_values_mode():
    resolved = run("values", [("AAPL", -2_000, ""), ("CASH", 3_000, "USD")], value_currency="CAD")
    assert shares(resolved, "AAPL") == pytest.approx(-2_000 / 1.4 / 200)  # a short
    cash = resolved.table.set_index("ticker").loc["CASH"]
    assert cash["quantity"] == 3_000 and cash["value_base"] == pytest.approx(4_200)


def test_unknown_ticker_is_reported_and_left_out():
    resolved = run("weights", [("AAPL", 50, ""), ("NOPE", 10, "")])
    assert resolved.problems == ["NOPE: Yahoo has no quote"]
    assert "NOPE" not in set(resolved.positions["symbol"])


def test_yahoo_tickers_are_used_as_entered():
    resolved = run("values", [("SHOP.TO", 1_000, "")])
    positions = add_tickers(resolved.positions, {"overrides": {}, "exchange_suffixes": {"TSE": ".TO"}})
    assert positions.loc[0, "ticker"] == "SHOP.TO"  # not mangled into SHOP-TO


# ── Pasting and saving ───────────────────────────────────────────────────────
def test_parse_pasted_lines():
    rows, unreadable = parse_pasted("AAPL 8%\nshop.to, 5,000\ncash 10% USD\nMSFT\t$12,500.50 USD\nBRK-B: -3\n\nhello world")
    assert list(rows["ticker"]) == ["AAPL", "SHOP.TO", "CASH", "MSFT", "BRK-B"]
    assert list(rows["amount"]) == [8, 5_000, 10, 12_500.50, -3]
    assert list(rows["currency"]) == ["", "", "USD", "USD", ""]
    assert unreadable == ["hello world"]


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "holdings.yaml"
    original = Holdings("values", "CAD", 50_000, pd.DataFrame(
        [("AAPL", 10_000, ""), ("cash", 500, "usd"), ("", None, "")], columns=["ticker", "amount", "currency"]))
    save_holdings(original, path)
    loaded = load_holdings(path)
    assert (loaded.input, loaded.value_currency, loaded.notional) == ("values", "CAD", 50_000)
    assert list(loaded.rows["ticker"]) == ["AAPL", "CASH"]          # blank row dropped, upper-cased
    assert loaded.rows.loc[1, "currency"] == "USD"


def test_missing_file_gives_empty_weights_portfolio(tmp_path):
    loaded = load_holdings(tmp_path / "nope.yaml")
    assert loaded.input == "weights" and loaded.rows.empty


def test_holdings_source_returns_the_standard_table(tmp_path, monkeypatch):
    path = tmp_path / "holdings.yaml"
    save_holdings(Holdings("weights", "listing", 100_000,
                           pd.DataFrame([("AAPL", 60, "")], columns=["ticker", "amount", "currency"])), path)
    monkeypatch.setattr(holdings_module, "holdings_path", lambda: path)
    monkeypatch.setattr(holdings_module, "live_quote", quote)
    monkeypatch.setattr(holdings_module, "live_units_per_usd", UNITS_PER_USD.get)
    positions = load_positions("holdings")
    for column in ["symbol", "exchange", "currency", "quantity", "is_cash", "ticker"]:
        assert column in positions.columns
    assert list(positions["ticker"].fillna("")) == ["AAPL", ""]     # AAPL + remainder cash


def test_empty_holdings_source_explains_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(holdings_module, "holdings_path", lambda: tmp_path / "holdings.yaml")
    with pytest.raises(ValueError, match="Manual entry"):
        load_positions("holdings")
