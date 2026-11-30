"""Manual holdings: tickers with % weights or dollar values -> the standard positions table.

For people who aren't on IBKR (or just want to try a portfolio): enter Yahoo tickers and either
weights or money amounts, in the dashboard or in data/holdings.yaml (gitignored):

    input: weights          # weights (% of the portfolio) | values (money amounts)
    value_currency: listing # values: the currency amounts are in (CAD, USD, ...), or `listing` =
                            # each holding's own currency (USD for AAPL, CAD for SHOP.TO)
    notional: 100000        # weights: portfolio size in the base currency (only for dollar figures)
    holdings:
      - {ticker: AAPL, amount: 8}
      - {ticker: SHOP.TO, amount: 5}
      - {ticker: CASH, amount: 10, currency: USD}

A row's own `currency` overrides value_currency (screenshots list each line's currency).
Weights that add to less than 100% leave the remainder as cash in the base currency; more than
100% is leverage (negative cash).
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from src.config import PROJECT_ROOT, load_settings, load_ticker_map

INPUT_TYPES = ("weights", "values")
LISTING = "listing"
CASH = "CASH"
ROW_COLUMNS = ["ticker", "amount", "currency"]


@dataclass
class Holdings:
    input: str = "weights"
    value_currency: str = LISTING
    notional: float = 100_000.0
    rows: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=ROW_COLUMNS))


def holdings_path() -> Path:
    """From settings.yaml; the RISK_TRACKER_HOLDINGS environment variable overrides it (tests use this)."""
    override = os.environ.get("RISK_TRACKER_HOLDINGS")
    return Path(override) if override else PROJECT_ROOT / load_settings()["paths"]["holdings"]


def load_holdings(path: Path | None = None) -> Holdings:
    path = path or holdings_path()
    if not path.exists():
        return Holdings()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = pd.DataFrame(data.get("holdings") or [], columns=ROW_COLUMNS)
    return Holdings(input=data.get("input", "weights"), value_currency=data.get("value_currency", LISTING),
                    notional=float(data.get("notional", 100_000)), rows=rows)


def save_holdings(holdings: Holdings, path: Path | None = None) -> None:
    path = path or holdings_path()
    rows = []
    for _, row in clean_rows(holdings.rows).iterrows():
        entry = {"ticker": row["ticker"], "amount": float(row["amount"])}
        if row["currency"]:
            entry["currency"] = row["currency"]
        rows.append(entry)
    data = {"input": holdings.input, "value_currency": holdings.value_currency,
            "notional": float(holdings.notional), "holdings": rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def clean_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Drop blank rows; upper-case tickers and currencies; amounts as numbers."""
    rows = rows.reindex(columns=ROW_COLUMNS).copy()
    for column in ["ticker", "currency"]:  # object first: an all-empty column loads as float NaN
        rows[column] = rows[column].astype("object").fillna("").astype(str).str.strip().str.upper()
    rows["amount"] = pd.to_numeric(rows["amount"].astype(str).str.replace(",", "").str.replace("$", ""),
                                   errors="coerce")
    return rows[(rows["ticker"] != "") & rows["amount"].notna()].reset_index(drop=True)


# "AAPL 8%", "SHOP.TO, 5,000", "cash 10% USD", "MSFT\t$12,500.50 USD", "BRK-B: -3"
PASTED_LINE = re.compile(
    r"^\s*(?P<ticker>[A-Za-z0-9][A-Za-z0-9.\-=^]*)[\s,;:]+\$?(?P<amount>[-+]?[\d,]*\.?\d+)\s*%?\s*(?P<currency>[A-Za-z]{3})?\s*$")


def parse_pasted(text: str) -> tuple[pd.DataFrame, list[str]]:
    """Rows from pasted lines like 'AAPL 8%' or 'SHOP.TO 5,000 CAD', plus lines it couldn't read."""
    rows, unreadable = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        match = PASTED_LINE.match(line)
        if not match:
            unreadable.append(line.strip())
            continue
        rows.append({"ticker": match["ticker"].upper(), "amount": float(match["amount"].replace(",", "")),
                     "currency": (match["currency"] or "").upper()})
    return pd.DataFrame(rows, columns=ROW_COLUMNS), unreadable


# ── Converting to positions ──────────────────────────────────────────────────
@dataclass
class ResolvedHoldings:
    positions: pd.DataFrame          # symbol, exchange, currency, quantity, yahoo_ticker (standard columns)
    table: pd.DataFrame              # per row: what it resolved to (currency, price, value, shares, weight)
    problems: list[str]              # rows left out (e.g. a ticker Yahoo doesn't know)
    total_value: float               # in the base currency (incl. cash)
    cash_remainder_weight: float     # weights mode: % left over as cash (negative = leverage)


def resolve(holdings: Holdings, base_currency: str, quote: Callable[[str], tuple[str, float]],
            units_per_usd: Callable[[str], float]) -> ResolvedHoldings:
    """Turn weights or money amounts into share quantities (pure: prices and FX are passed in).

    quote(ticker) -> (listing currency, latest price in that currency); raises ValueError if unknown.
    units_per_usd(currency) -> units of that currency per 1 USD (1.0 for USD).
    """
    def rate(from_currency: str, to_currency: str) -> float:
        """Units of `to_currency` per 1 unit of `from_currency`, at today's rates."""
        return units_per_usd(to_currency) / units_per_usd(from_currency)

    rows = clean_rows(holdings.rows)
    weights_mode = holdings.input == "weights"
    positions, table, problems = [], [], []

    def add(ticker, currency, quantity, value_base, price=None, amount=None):
        is_cash = ticker == CASH
        positions.append({"symbol": ticker, "exchange": "", "currency": currency, "quantity": quantity,
                          "yahoo_ticker": "" if is_cash else ticker})
        table.append({"ticker": ticker, "currency": currency, "price": price, "amount": amount,
                      "value_base": value_base, "quantity": quantity})

    for _, row in rows.iterrows():
        ticker, amount, row_currency = row["ticker"], float(row["amount"]), row["currency"]
        if ticker == CASH:
            currency = row_currency or (holdings.value_currency
                                        if not weights_mode and holdings.value_currency != LISTING else base_currency)
            if weights_mode:
                value_base = amount / 100 * holdings.notional
                quantity = value_base * rate(base_currency, currency)
            else:
                quantity = amount                       # a cash amount is already in its own currency
                value_base = amount * rate(currency, base_currency)
            add(CASH, currency, quantity, value_base, amount=amount)
            continue

        try:
            listing, price = quote(ticker)
        except ValueError as error:
            problems.append(f"{ticker}: {error}")
            continue
        if weights_mode:
            value_base = amount / 100 * holdings.notional
            value_listing = value_base * rate(base_currency, listing)
        else:
            entered_in = row_currency or holdings.value_currency
            entered_in = listing if entered_in in ("", LISTING) else entered_in
            value_listing = amount * rate(entered_in, listing)   # the FX toggle: convert at today's rate
            value_base = value_listing * rate(listing, base_currency)
        add(ticker, listing, value_listing / price, value_base, price=price, amount=amount)

    remainder = 0.0
    if weights_mode:
        remainder = 100.0 - float(rows["amount"].sum()) if len(rows) else 0.0
        if abs(remainder) > 1e-9:
            add(CASH, base_currency, remainder / 100 * holdings.notional, remainder / 100 * holdings.notional,
                amount=remainder)
            table[-1]["ticker"] = "CASH (remainder)"

    table_frame = pd.DataFrame(table, columns=["ticker", "currency", "price", "amount", "value_base", "quantity"])
    total = float(table_frame["value_base"].sum()) if len(table_frame) else 0.0
    table_frame["weight"] = table_frame["value_base"] / total if total else float("nan")
    return ResolvedHoldings(pd.DataFrame(positions), table_frame, problems, total, remainder)


def live_quote(ticker: str) -> tuple[str, float]:
    """Listing currency and latest close (major units, e.g. pounds not pence) from Yahoo."""
    from src.data.prices import get_close_history, listing_currency
    currency, divisor = listing_currency(ticker)
    try:
        return currency, float(get_close_history(ticker).dropna().iloc[-1]) / divisor
    except Exception as error:
        raise ValueError(f"no price data ({error})") from None


def live_units_per_usd(currency: str) -> float:
    from src.data.prices import get_fx_per_usd
    return 1.0 if currency == "USD" else float(get_fx_per_usd(currency).dropna().iloc[-1])


def resolve_live(holdings: Holdings) -> ResolvedHoldings:
    return resolve(holdings, load_settings()["base_currency"], live_quote, live_units_per_usd)


def load_positions_holdings() -> pd.DataFrame:
    """The standard positions table from data/holdings.yaml."""
    from src.data.positions import add_tickers
    holdings = load_holdings()
    if clean_rows(holdings.rows).empty:
        raise ValueError("No manual holdings yet: add them in the dashboard (Positions: Manual entry), "
                         f"or in {holdings_path().name}.")
    resolved = resolve_live(holdings)
    for problem in resolved.problems:
        print(f"Holdings: left out {problem}")
    return add_tickers(resolved.positions, load_ticker_map())
