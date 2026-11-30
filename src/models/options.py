"""Options: implied volatility from the market price, Black-Scholes delta, delta-adjusted exposure.

An option's factor exposure is roughly that of `delta` shares of its underlying per share of
contract: a call with delta 0.6 on 100 shares moves like 60 shares. So an option counts toward
exposures as delta x multiplier x quantity x underlying price, and its premium counts toward NLV.

Assumptions (stated in the dashboard): Black-Scholes (European exercise, no dividends), and a
linear (delta-only) approximation, so large moves are approximate (no gamma).
"""

import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

VOL_BOUNDS = (1e-4, 5.0)  # 0.01% to 500% a year


def _d1(spot, strike, years, rate, vol):
    return (math.log(spot / strike) + (rate + 0.5 * vol ** 2) * years) / (vol * math.sqrt(years))


def black_scholes_price(spot, strike, years, rate, vol, is_call) -> float:
    d1 = _d1(spot, strike, years, rate, vol)
    d2 = d1 - vol * math.sqrt(years)
    discounted_strike = strike * math.exp(-rate * years)
    if is_call:
        return spot * norm.cdf(d1) - discounted_strike * norm.cdf(d2)
    return discounted_strike * norm.cdf(-d2) - spot * norm.cdf(-d1)


def black_scholes_delta(spot, strike, years, rate, vol, is_call) -> float:
    d1 = _d1(spot, strike, years, rate, vol)
    return norm.cdf(d1) if is_call else norm.cdf(d1) - 1.0


def implied_vol(price, spot, strike, years, rate, is_call) -> float | None:
    """The volatility at which Black-Scholes reproduces `price`; None if no volatility can.

    A price outside the no-arbitrage range (e.g. a stale quote below intrinsic value) has no
    implied volatility.
    """
    if years <= 0 or price is None or not price > 0 or not spot > 0:
        return None
    discounted_strike = strike * math.exp(-rate * years)
    lower = max(spot - discounted_strike, 0.0) if is_call else max(discounted_strike - spot, 0.0)
    upper = spot if is_call else discounted_strike
    if not lower < price < upper:
        return None
    gap = lambda vol: black_scholes_price(spot, strike, years, rate, vol, is_call) - price  # noqa: E731
    low, high = VOL_BOUNDS
    if gap(low) * gap(high) > 0:
        return None
    return float(brentq(gap, low, high))


def intrinsic_delta(spot, strike, is_call) -> float:
    """Delta if the option were exercised now: 1/0 for calls, -1/0 for puts, by moneyness."""
    if is_call:
        return 1.0 if spot > strike else 0.0
    return -1.0 if spot < strike else 0.0


def option_exposures(options: pd.DataFrame, underlying_price: dict[str, float], rate: float,
                     today: pd.Timestamp) -> pd.DataFrame:
    """Per option row: implied vol, delta (and how it was found) and equivalent underlying shares.

    `rate` is the annual risk-free rate (continuously compounded). When no implied vol can be
    solved, delta falls back to the intrinsic delta and `delta_source` says so (flagged in the UI).
    """
    rows = {}
    for index, option in options.iterrows():
        is_call = option["put_call"] == "C"
        spot = underlying_price.get(option["ticker"])
        years = max((option["expiry"] - today).days, 0) / 365.0 if pd.notna(option["expiry"]) else 0.0
        vol, delta, source = None, None, "no underlying price"
        if spot is not None:
            vol = implied_vol(option["mark_price"], spot, option["strike"], years, rate, is_call)
            if vol is not None:
                delta, source = black_scholes_delta(spot, option["strike"], years, rate, vol, is_call), "implied vol"
            else:
                delta = intrinsic_delta(spot, option["strike"], is_call)
                source = "intrinsic: expired" if years <= 0 else "intrinsic: no implied vol from the price"
        rows[index] = {
            "symbol": option["symbol"], "ticker": option["ticker"], "put_call": option["put_call"],
            "strike": option["strike"], "expiry": option["expiry"], "quantity": option["quantity"],
            "multiplier": option["multiplier"], "mark_price": option["mark_price"], "underlying_price": spot,
            "years": years, "implied_vol": vol, "delta": delta, "delta_source": source,
            "equivalent_shares": (delta * option["multiplier"] * option["quantity"]) if delta is not None else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
