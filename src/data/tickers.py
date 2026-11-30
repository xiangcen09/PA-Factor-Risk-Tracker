"""Map IBKR symbols to yfinance tickers, using the rules in config/ticker_map.yaml."""


def price_ticker(symbol: str, exchange: str, ticker_map: dict) -> str:
    """yfinance ticker for an IBKR symbol: override first, else symbol + exchange suffix."""
    overrides = ticker_map.get("overrides") or {}
    if symbol in overrides:
        return overrides[symbol]

    suffixes = ticker_map.get("exchange_suffixes") or {}
    suffix = suffixes.get((exchange or "").strip().upper(), "")
    raw = symbol.strip()
    # Some IBKR symbols already carry the exchange suffix (Tokyo: "7203.T"): don't double it,
    # and don't mistake its dot for a share class.
    if suffix and raw.upper().endswith(suffix.upper()):
        raw = raw[: -len(suffix)]
    # Yahoo writes share classes with a dash: IBKR "RCI.B" / "BRK B" -> "RCI-B" / "BRK-B".
    return raw.replace(".", "-").replace(" ", "-") + suffix
