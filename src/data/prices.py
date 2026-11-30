"""Daily adjusted-close prices and FX rates via yfinance, cached to data/cache/ as parquet.

This is the ONLY module that talks to yfinance. yfinance is unofficial and can break or
rate-limit, so every ticker is cached separately and downloads are retried gently.
"""

import json

import pandas as pd
import yfinance as yf

from src.config import cache_dir, load_settings
from src.data.cache import load_or_build, with_retries

# Yahoo quotes "XXX=X" as units of currency XXX per 1 USD (e.g. CAD=X ~ 1.38).
FX_TICKER_FORMAT = "{currency}=X"

# Some exchanges quote prices in a minor unit: London in pence (GBp), Johannesburg in cents (ZAc),
# Tel Aviv in agorot (ILA). Price / divisor = price in the major currency.
MINOR_UNITS = {"GBp": ("GBP", 100.0), "GBX": ("GBP", 100.0), "ZAc": ("ZAR", 100.0), "ILA": ("ILS", 100.0)}


def get_quote_currency(ticker: str, refresh: bool = False) -> str:
    """The currency Yahoo quotes `ticker` in (e.g. 'USD', 'CAD', 'GBp'), cached in data/cache/.

    Raises ValueError for a ticker Yahoo doesn't know.
    """
    path = cache_dir() / "quote_currencies.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if ticker in known and not refresh:
        return known[ticker]

    def fetch() -> str:
        try:
            return yf.Ticker(ticker).fast_info.currency
        except KeyError:
            raise ValueError(f"Yahoo has no quote for {ticker!r}") from None

    currency = with_retries(fetch, attempts=2)
    if not currency:
        raise ValueError(f"Yahoo has no quote for {ticker!r}")
    known[ticker] = currency
    path.write_text(json.dumps(known, indent=1, sort_keys=True), encoding="utf-8")
    return currency


def listing_currency(ticker: str, refresh: bool = False) -> tuple[str, float]:
    """(major currency, divisor): e.g. ('GBP', 100) for a London stock quoted in pence."""
    currency = get_quote_currency(ticker, refresh)
    return MINOR_UNITS.get(currency, (currency.upper(), 1.0))


def download_close_history(ticker: str, start: str) -> pd.DataFrame:
    """Daily total-return closes for one ticker (auto_adjust folds dividends and splits in)."""

    def fetch() -> pd.DataFrame:
        history = yf.Ticker(ticker).history(start=start, auto_adjust=True)
        if history.empty:
            raise ValueError(f"yfinance returned no data for {ticker}")
        return history

    history = with_retries(fetch)
    # yfinance stamps each day with the exchange's time zone; we only need the calendar date.
    dates = pd.DatetimeIndex(history.index).tz_localize(None).normalize()
    return pd.DataFrame({"close": history["Close"].to_numpy()}, index=pd.Index(dates, name="date"))


def is_fx_ticker(ticker: str) -> bool:
    return ticker.endswith("=X")


def align_fx_to_session(rates: pd.Series) -> pd.Series:
    """Move each Yahoo FX value back one row, to the trading session it actually closes.

    Yahoo stamps FX bars with the date of the session they OPEN (00:00 London), so the value
    labeled D is the rate at the end of the previous session. Measured: FXC's return on day t
    correlates 0.91 with the CAD=X move labeled t+1, and 0.10 with the one labeled t. Without this,
    every currency conversion would use the wrong day's rate.
    """
    return rates.shift(-1).dropna()


def get_close_history(ticker: str, refresh: bool = False) -> pd.Series:
    """One ticker's daily closes, from cache unless refresh=True (FX rates aligned to sessions)."""
    start = str(load_settings()["history_start"])
    path = cache_dir() / f"prices_{ticker}.parquet"
    closes = load_or_build(path, lambda: download_close_history(ticker, start), refresh)["close"].rename(ticker)
    return align_fx_to_session(closes) if is_fx_ticker(ticker) else closes


def get_closes(tickers: list[str], refresh: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    """Closes for many tickers as one table (dates x tickers), plus {ticker: error} for failures.

    Failures are returned, not swallowed, so they can be listed in a warning.
    """
    series, failed = [], {}
    for ticker in dict.fromkeys(tickers):  # de-duplicate, keep order
        try:
            series.append(get_close_history(ticker, refresh))
        except Exception as error:
            failed[ticker] = str(error)
    closes = pd.concat(series, axis=1, sort=True) if series else pd.DataFrame()
    return closes, failed


def get_fx_per_usd(currency: str, refresh: bool = False) -> pd.Series:
    """Daily rate in units of `currency` per 1 USD. Never called for USD itself."""
    return get_close_history(FX_TICKER_FORMAT.format(currency=currency), refresh).rename(currency)


def to_usd_prices(local_prices: pd.Series, fx_per_usd: pd.Series) -> pd.Series:
    """Convert a foreign-currency price series to USD on the asset's own trading dates.

    USD price = local price / (local currency per USD). Returns computed from this series include
    the currency move: a CAD stock that is flat while CAD weakens loses money in USD terms.
    FX trades on more days than any one exchange; on a date with no FX quote we use the last one.
    (Yahoo FX closes are not stamped at exactly the TSX close; that small timing gap is accepted.)
    """
    rate = fx_per_usd.reindex(fx_per_usd.index.union(local_prices.index)).ffill()
    return local_prices / rate.reindex(local_prices.index)


def get_usd_closes(positions: pd.DataFrame, refresh: bool = False) -> tuple[pd.DataFrame, dict[str, str]]:
    """USD closes for every non-cash holding (columns = ticker), plus failures.

    Factor regressions run in USD because the factors are USD returns.
    """
    holdings = positions[~positions["is_cash"]]
    closes, failed = get_closes(list(holdings["ticker"]), refresh)

    fx_cache: dict[str, pd.Series] = {}
    for ticker, currency in zip(holdings["ticker"], holdings["currency"]):
        if currency == "USD" or ticker not in closes:
            continue
        try:
            if currency not in fx_cache:
                fx_cache[currency] = get_fx_per_usd(currency, refresh)
        except Exception as error:
            failed[ticker] = f"no {currency}/USD rate: {error}"
            closes = closes.drop(columns=ticker)
            continue
        listed_dates = closes[ticker].dropna()
        closes[ticker] = to_usd_prices(listed_dates, fx_cache[currency])
    return closes, failed
