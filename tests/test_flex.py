"""IBKR Flex loader on a made-up statement (fake account U0000000). No network, no real secrets."""

from pathlib import Path

import pandas as pd
import pytest

from src.data import flex
from src.data.positions import load_positions

SAMPLE = (Path(__file__).parent / "fixtures" / "flex_sample.xml").read_bytes()


@pytest.fixture
def parsed():
    return flex.parse_statement(SAMPLE)


def test_stocks_options_and_cash_are_read(parsed):
    rows = parsed.positions
    assert list(rows["symbol"]) == ["AAPL", "RY", "IWM", "AAPL 261218C00200000", "CASH", "CASH"]
    assert list(rows.loc[rows["symbol"] == "CASH", "currency"]) == ["CAD", "USD"]  # BASE_SUMMARY dropped
    assert rows.loc[rows["symbol"] == "IWM", "quantity"].item() == -10           # short stays negative


def test_lot_rows_are_not_double_counted(parsed):
    assert (parsed.positions["symbol"] == "AAPL").sum() == 1


def test_unsupported_asset_classes_are_listed_not_hidden(parsed):
    assert parsed.unsupported == ["T 4 1/2 11/15/33 (BOND)"]


def test_dust_cash_balances_are_ignored(parsed):
    assert "HKD" not in set(parsed.positions["currency"])  # 1e-09 HKD left over from an old trade


def test_reported_nav_for_reconciliation(parsed):
    assert parsed.reported_nav == 108000
    assert parsed.nav_currency == "CAD"  # omitted in the query: "NAV in Base" is the base currency
    assert parsed.report_date == pd.Timestamp("2026-11-27")


def test_same_table_as_the_csv_loader(monkeypatch):
    monkeypatch.setattr(flex, "get_statement", lambda refresh=False: SAMPLE)
    positions = load_positions("flex")
    for column in ["symbol", "exchange", "currency", "quantity", "is_cash", "ticker"]:
        assert column in positions.columns
    tickers = dict(zip(positions["symbol"], positions["ticker"]))
    assert tickers["RY"] == "RY.TO"                         # same ticker mapping as the CSV
    option = positions[positions["is_option"]].iloc[0]
    assert option["ticker"] == "AAPL"                       # priced off its underlying
    assert (option["multiplier"], option["strike"], option["put_call"]) == (100, 200, "C")
    assert option["expiry"] == pd.Timestamp("2026-12-18")


def test_missing_credentials_give_setup_instructions(monkeypatch):
    monkeypatch.setattr(flex, "load_env", lambda: {})
    with pytest.raises(ValueError, match="ibkr_flex_setup"):
        flex.credentials()


def test_download_errors_never_show_the_token(monkeypatch):
    monkeypatch.setattr(flex, "load_env", lambda: {flex.TOKEN_KEY: "SECRET123", flex.QUERY_KEY: "987654"})

    def failing_download(token, query_id):
        raise ConnectionError(f"GET https://ibkr.example/SendRequest?t={token}&q={query_id} timed out")

    monkeypatch.setattr(flex.client, "download", failing_download)
    with pytest.raises(ValueError) as error:
        flex.download_statement()
    assert "SECRET123" not in str(error.value) and "987654" not in str(error.value)
    assert error.value.__cause__ is None and error.value.__suppress_context__  # no chained traceback with the URL


def test_statement_is_cached(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(flex, "statement_path", lambda: tmp_path / "flex.xml")
    monkeypatch.setattr(flex, "download_statement", lambda: calls.append(1) or SAMPLE)
    flex.get_statement()
    flex.get_statement()
    flex.get_statement(refresh=True)
    assert len(calls) == 2
