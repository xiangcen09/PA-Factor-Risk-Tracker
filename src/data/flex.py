"""IBKR Flex Query positions: download the statement and parse it into the standard positions table.

READ-ONLY: this module downloads a report through IBKR's Flex Web Service. It has no way to place,
modify or cancel orders. Setup steps (which Flex sections and fields): docs/ibkr_flex_setup.md.

    uv run python -m src.data.flex --check     # download, parse, and print a summary (no secrets)
"""

import argparse
from dataclasses import dataclass, field
from xml.etree import ElementTree

import pandas as pd
from ibflex import client, parser

from src.config import PROJECT_ROOT, load_env, load_settings, load_ticker_map
from src.data.positions import CASH_SYMBOL, OPTION, add_tickers

TOKEN_KEY, QUERY_KEY = "IBKR_FLEX_TOKEN", "IBKR_FLEX_QUERY_ID"
SUPPORTED = {"STK", OPTION}  # stocks and ETFs (IBKR files ETFs under STK), and equity options
DUST = 0.01  # cash balances smaller than this (e.g. 1e-09 HKD left from an old trade) are ignored


@dataclass
class FlexStatementData:
    positions: pd.DataFrame                    # raw rows: symbol, exchange, currency, quantity, option fields
    reported_nav: float | None                 # IBKR's own net asset value, in its base currency
    nav_currency: str | None
    report_date: pd.Timestamp | None
    unsupported: list[str] = field(default_factory=list)   # positions of other asset classes, left out


def credentials() -> tuple[str, str]:
    env = load_env()
    token, query_id = env.get(TOKEN_KEY), env.get(QUERY_KEY)
    if not token or not query_id:
        raise ValueError(f"IBKR Flex is not set up: copy .env.example to .env and fill in {TOKEN_KEY} and "
                         f"{QUERY_KEY} (see docs/ibkr_flex_setup.md).")
    return token, query_id


def statement_path():
    return PROJECT_ROOT / load_settings()["paths"]["flex_statement"]


def download_statement() -> bytes:
    """Fetch a fresh statement from IBKR. Error messages are scrubbed of the token."""
    token, query_id = credentials()
    try:
        return client.download(token, query_id)
    except client.ResponseCodeError as error:
        raise ValueError(f"IBKR Flex refused the request (code {error.code}): {error.msg}") from None
    except Exception as error:  # e.g. network errors, whose text can include the request URL
        message = str(error).replace(token, "***").replace(query_id, "***")
        raise ValueError(f"Could not download the IBKR Flex statement: {message}") from None


def get_statement(refresh: bool = False) -> bytes:
    """The cached statement (data/cache/, gitignored), downloading it if missing or refresh=True."""
    path = statement_path()
    if path.exists() and not refresh:
        return path.read_bytes()
    xml = download_statement()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(xml)
    return xml


def _value(enum_or_text) -> str:
    return getattr(enum_or_text, "value", enum_or_text) or ""


def without_base_summary(xml: bytes) -> bytes:
    """Drop the Cash Report's BASE_SUMMARY total row: ibflex 1.2 rejects it as an unknown currency,
    and only the per-currency rows are needed (each currency is its own cash holding)."""
    root = ElementTree.fromstring(xml)
    for report in root.iter("CashReport"):
        for row in list(report):
            if row.get("currency") == "BASE_SUMMARY":
                report.remove(row)
    return ElementTree.tostring(root)


def parse_statement(xml: bytes) -> FlexStatementData:
    """Open positions (stocks/ETFs and options), cash per currency, and IBKR's reported NAV."""
    statement = parser.parse(without_base_summary(xml)).FlexStatements[0]

    rows, unsupported = [], []
    for position in statement.OpenPositions:
        if position.levelOfDetail and position.levelOfDetail.upper() != "SUMMARY":
            continue  # lot-level detail rows repeat the summary
        asset_class = _value(position.assetCategory)
        if asset_class not in SUPPORTED:
            unsupported.append(f"{position.symbol} ({asset_class})")
            continue
        is_option = asset_class == OPTION
        rows.append({
            "symbol": " ".join(str(position.symbol).split()),
            # An option is priced off its underlying, so it carries the underlying's exchange.
            "exchange": (position.underlyingListingExchange if is_option else position.listingExchange) or "",
            "currency": position.currency,
            "quantity": float(position.position),  # signed: shorts are negative
            "asset_class": asset_class,
            "underlying": position.underlyingSymbol if is_option else "",
            "multiplier": float(position.multiplier or 1),
            "strike": float(position.strike) if position.strike is not None else None,
            "expiry": position.expiry,
            "put_call": _value(position.putCall),
            "mark_price": float(position.markPrice) if position.markPrice is not None else None,
        })

    for cash in statement.CashReport:
        if cash.currency and cash.endingCash and abs(cash.endingCash) >= DUST:
            rows.append({"symbol": CASH_SYMBOL, "exchange": "", "currency": cash.currency,
                         "quantity": float(cash.endingCash), "asset_class": "CASH"})

    nav = statement.EquitySummaryInBase[-1] if statement.EquitySummaryInBase else None
    # "NAV in Base" is in the account's base currency even when the query omits the Currency field.
    nav_currency = (nav.currency if nav is not None and nav.currency else load_settings()["base_currency"])
    return FlexStatementData(
        positions=pd.DataFrame(rows),
        reported_nav=float(nav.total) if nav is not None and nav.total is not None else None,
        nav_currency=nav_currency if nav is not None else None,
        report_date=pd.Timestamp(nav.reportDate) if nav is not None and nav.reportDate else None,
        unsupported=unsupported,
    )


def load_positions_flex(refresh: bool = False) -> pd.DataFrame:
    """The standard positions table from the IBKR Flex statement (same format as the CSV loader)."""
    data = parse_statement(get_statement(refresh))
    if data.unsupported:
        print(f"Flex: left out unsupported positions: {', '.join(data.unsupported)}")
    return add_tickers(data.positions, load_ticker_map())


def reported_nav(refresh: bool = False) -> tuple[float | None, str | None, pd.Timestamp | None]:
    data = parse_statement(get_statement(refresh))
    return data.reported_nav, data.nav_currency, data.report_date


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arguments.add_argument("--check", action="store_true", help="download a fresh statement and summarize it")
    if arguments.parse_args().check:
        summary = parse_statement(get_statement(refresh=True))
        table = add_tickers(summary.positions, load_ticker_map())
        print(f"Statement date: {summary.report_date.date() if summary.report_date is not None else 'n/a'}")
        print(f"IBKR NAV: {summary.reported_nav:,.0f} {summary.nav_currency}" if summary.reported_nav else "IBKR NAV: n/a")
        print(table[["symbol", "exchange", "currency", "quantity", "asset_class", "ticker"]]
              .to_string(index=False, formatters={"quantity": "{:,.2f}".format}))
        if summary.unsupported:
            print("Left out (unsupported asset classes):", ", ".join(summary.unsupported))
