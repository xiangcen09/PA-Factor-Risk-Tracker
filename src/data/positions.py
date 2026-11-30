"""Load holdings from a hand-written CSV or an IBKR Flex statement. Read-only.

Every loader returns the same table, so the rest of the code doesn't care where positions came from:
    symbol, exchange, currency, quantity, is_cash, ticker,
    asset_class, underlying, multiplier, strike, expiry, put_call, mark_price, is_option
Cash is a row with symbol CASH (one per currency); quantity is the cash amount. Cash has zero beta.
Options (asset_class OPT) are priced off their underlying: `ticker` is the UNDERLYING's price ticker
and `exchange` its exchange; `mark_price` is the option's own price (per share, before multiplier).
"""

from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_settings, load_ticker_map
from src.data.tickers import price_ticker

REQUIRED_COLUMNS = ["symbol", "exchange", "currency", "quantity"]
OPTIONAL_COLUMNS = {"asset_class": "", "underlying": "", "multiplier": 1.0, "strike": None,
                    "expiry": None, "put_call": "", "mark_price": None,
                    "yahoo_ticker": ""}  # set when the ticker is already in Yahoo form (manual entry)
CASH_SYMBOL = "CASH"
OPTION = "OPT"


POSITION_SOURCES = ["csv", "flex", "holdings"]


def load_positions(source: str | None = None, refresh: bool = False) -> pd.DataFrame:
    """Positions from the configured source (settings.yaml `positions_source`).

    csv: data/positions.csv (quantities) | flex: IBKR Flex Query | holdings: data/holdings.yaml
    (tickers with % weights or dollar values, entered in the dashboard or imported from a screenshot).
    """
    source = source or load_settings().get("positions_source", "csv")
    if source == "csv":
        return load_positions_csv()
    if source == "flex":
        from src.data.flex import load_positions_flex  # only needed (and only touches IBKR) when chosen
        return load_positions_flex(refresh=refresh)
    if source == "holdings":
        from src.data.holdings import load_positions_holdings
        return load_positions_holdings()
    raise ValueError(f"Unknown positions_source {source!r}: use one of {POSITION_SOURCES}")


def positions_fingerprint(source: str | None = None) -> str:
    """Changes whenever the positions behind `source` change (file modified time), for cache keys."""
    source = source or load_settings().get("positions_source", "csv")
    paths = load_settings()["paths"]
    if source == "holdings":
        from src.data.holdings import holdings_path
        path = holdings_path()
    else:
        file = {"csv": paths["positions_csv"], "flex": paths["flex_statement"]}.get(source)
        path = PROJECT_ROOT / file if file else None
    return f"{source}:{path.stat().st_mtime_ns}" if path and path.exists() else f"{source}:none"


def load_positions_csv(path: Path | None = None) -> pd.DataFrame:
    """Read the hand-written positions CSV and add the price ticker for each holding."""
    if path is None:
        path = PROJECT_ROOT / load_settings()["paths"]["positions_csv"]
    if not Path(path).exists():
        raise ValueError(f"No positions file at {path}. To try the tool, copy data/positions.example.csv to "
                         "data/positions.csv (then edit it with your holdings), or connect IBKR: "
                         "see docs/ibkr_flex_setup.md.")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw.columns = [column.strip().lower() for column in raw.columns]

    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    positions = pd.DataFrame({
        "symbol": raw["symbol"].str.strip().str.upper(),
        "exchange": raw["exchange"].str.strip().str.upper(),
        "currency": raw["currency"].str.strip().str.upper(),
        # Shorts are negative quantities, so they become negative weights later.
        "quantity": pd.to_numeric(raw["quantity"], errors="raise"),
    })
    for column in OPTIONAL_COLUMNS:
        if column in raw.columns:
            positions[column] = raw[column].str.strip().replace("", None)
    return add_tickers(positions, load_ticker_map())


def add_tickers(positions: pd.DataFrame, ticker_map: dict) -> pd.DataFrame:
    """Fill optional columns, flag cash and options, and add each holding's yfinance ticker."""
    positions = positions.copy()
    for column, default in OPTIONAL_COLUMNS.items():
        if column not in positions.columns:
            positions[column] = default
    positions["asset_class"] = positions["asset_class"].fillna("").astype(str).str.upper()
    positions["put_call"] = positions["put_call"].fillna("").astype(str).str.upper().str[:1]
    positions["underlying"] = positions["underlying"].fillna("").astype(str).str.upper()
    for column in ["multiplier", "strike", "mark_price"]:
        positions[column] = pd.to_numeric(positions[column], errors="coerce")
    positions["multiplier"] = positions["multiplier"].fillna(1.0)
    positions["expiry"] = pd.to_datetime(positions["expiry"], errors="coerce")

    positions["is_cash"] = positions["symbol"] == CASH_SYMBOL
    positions["is_option"] = positions["asset_class"] == OPTION
    positions["yahoo_ticker"] = positions["yahoo_ticker"].fillna("").astype(str).str.strip()
    positions["ticker"] = [
        None if is_cash else (yahoo or price_ticker(underlying if is_option else symbol, exchange, ticker_map))
        for symbol, underlying, exchange, is_cash, is_option, yahoo in zip(
            positions["symbol"], positions["underlying"], positions["exchange"],
            positions["is_cash"], positions["is_option"], positions["yahoo_ticker"])
    ]
    return positions
