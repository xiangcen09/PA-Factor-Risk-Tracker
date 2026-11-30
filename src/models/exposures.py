"""Per-holding betas -> portfolio exposures (weighted sum) and per-holding attribution.

Core design: today's weights applied to each holding's own return history. Portfolio beta is
sum(weight x holding beta), which equals regressing the synthetic portfolio (OLS is linear),
and it shows which names drive each exposure.
"""

from dataclasses import dataclass

import pandas as pd

from src.models.regression import RegressionResult, RegressionSpec, run_regression

CASH_PREFIX = "CASH_"


# ── Weights ──────────────────────────────────────────────────────────────────
def compute_weights(positions: pd.DataFrame, last_local_price: dict[str, float],
                    units_per_usd: dict[str, float], base_currency: str,
                    option_shares: pd.Series | None = None) -> pd.DataFrame:
    """Each holding's market value and exposure in the base currency, and its weight.

    weight = exposure / net liquidation value (NLV = sum of market values, incl. cash).
    Stocks and cash: exposure = market value. Options (delta-adjusted): market value = premium
    (quantity x multiplier x option price) counts toward NLV, while exposure = equivalent shares
    (`option_shares`, by positions row) x underlying price, added to the UNDERLYING's row so the
    option carries the underlying's betas.
    Holdings are keyed by price ticker; cash by CASH_<currency>. Shorts have negative value,
    so negative weight. A holding with no price gets NaN and is left out of the total.
    `units_per_usd` maps currency -> units per 1 USD (USD itself = 1).
    """
    is_option = positions["is_option"] if "is_option" in positions else pd.Series(False, index=positions.index)
    rows = []
    for index, position in positions.iterrows():
        currency = position["currency"]
        to_base = units_per_usd[base_currency] / units_per_usd[currency]
        if position["is_cash"]:
            holding, local_value = f"{CASH_PREFIX}{currency}", position["quantity"]
            local_exposure = local_value
        elif is_option[index]:
            holding = position["ticker"]
            price = last_local_price.get(holding)
            mark = position["mark_price"] if pd.notna(position["mark_price"]) else 0.0
            local_value = position["quantity"] * position["multiplier"] * mark
            shares = option_shares.get(index, float("nan")) if option_shares is not None else float("nan")
            local_exposure = shares * price if price is not None else float("nan")
        else:
            holding = position["ticker"]
            price = last_local_price.get(holding)
            local_value = position["quantity"] * price if price is not None else float("nan")
            local_exposure = local_value
        symbol = position["symbol"]
        if is_option[index] and position.get("underlying"):
            symbol = position["underlying"]  # an option is shown under its underlying
        rows.append({"holding": holding, "currency": currency, "is_cash": position["is_cash"], "symbol": symbol,
                     "market_value": local_value * to_base, "exposure_value": local_exposure * to_base})

    def total(values):
        return values.sum(min_count=1)

    table = pd.DataFrame(rows).groupby("holding", sort=False).agg(
        symbol=("symbol", "first"), currency=("currency", "first"), is_cash=("is_cash", "first"),
        market_value=("market_value", total), exposure_value=("exposure_value", total))
    table["weight"] = table["exposure_value"] / table["market_value"].sum()
    return table


def currency_exposure(weights: pd.DataFrame) -> pd.Series:
    """% of net liquidation value by currency (listing currency for stocks, plus cash).

    For a CAD investor, the USD share is the unhedged USD exposure: if USD falls 10% vs. CAD,
    that slice of the portfolio loses 10% in CAD terms.
    """
    return weights.groupby("currency")["weight"].sum().sort_values(ascending=False)


# ── Per-holding regressions ──────────────────────────────────────────────────
@dataclass
class HoldingRegression:
    holding: str
    status: str                      # ok | short_history | proxy | not_regressed
    used: str | None                 # whose returns were regressed (the holding, or its proxy)
    own_observations: int
    note: str
    result: RegressionResult | None


def window_dates(factors: pd.DataFrame, spec: RegressionSpec) -> pd.DatetimeIndex:
    """The trailing `window` dates on which every factor has a value."""
    return factors.dropna().index[-spec.window:]


def regress_holdings(excess_returns: pd.DataFrame, factors: pd.DataFrame, spec: RegressionSpec,
                     proxies: dict[str, str] | None = None,
                     holdings: list[str] | None = None,
                     ridge_penalty: float = 0.0, penalized: tuple | list = ()) -> dict[str, HoldingRegression]:
    """Regress each holding on the trailing window, handling short histories.

    - enough history (>= min_observations): regress its own returns          -> "ok"
    - short history, proxy assigned (and the proxy has enough history):
      use the proxy's betas                                                   -> "proxy"
    - short history, no proxy: regress whatever data there is                 -> "short_history"
    - below absolute_min_observations: can't regress; beta counts as 0        -> "not_regressed"

    `excess_returns` holds one column per holding plus any proxy tickers. `holdings` defaults to
    every column that isn't only there as a proxy. `factors` should already be orthogonalized
    for this window (see analysis.window_factors). Ridge settings pass through to run_regression.
    """
    proxies = proxies or {}
    if holdings is None:
        holdings = [column for column in excess_returns.columns if column not in set(proxies.values())]
    dates = window_dates(factors, spec)
    window_factors = factors.loc[dates]

    def sample(column: str) -> pd.Series:
        if column not in excess_returns:
            return pd.Series(dtype=float)
        return excess_returns[column].reindex(dates).dropna()

    regressions = {}
    for holding in holdings:
        own = sample(holding)
        n_own = len(own)
        proxy = proxies.get(holding)

        if n_own >= spec.min_observations:
            status, used, note = "ok", holding, ""
        elif proxy is not None and len(sample(proxy)) >= spec.min_observations:
            status, used = "proxy", proxy
            note = f"only {n_own} own observations (< {spec.min_observations}); using {proxy}'s betas"
        elif n_own >= spec.absolute_min_observations:
            status, used = "short_history", holding
            note = f"only {n_own} observations (< {spec.min_observations}); betas are noisy"
            if proxy is not None:
                note += f"; proxy {proxy} also lacks history"
            else:
                note += "; consider a proxy in config/ticker_map.yaml"
        else:
            status, used = "not_regressed", None
            note = (f"only {n_own} observations (< {spec.absolute_min_observations}); "
                    f"beta counted as 0. Assign a proxy in config/ticker_map.yaml")

        result = run_regression(sample(used), window_factors, spec, ridge_penalty, penalized) if used else None
        regressions[holding] = HoldingRegression(holding, status, used, n_own, note, result)
    return regressions


def beta_table(regressions: dict[str, HoldingRegression]) -> pd.DataFrame:
    """Holdings x factors betas, for holdings that were regressed."""
    rows = {holding: r.result.betas for holding, r in regressions.items() if r.result is not None}
    return pd.DataFrame(rows).T


# ── Portfolio exposures ──────────────────────────────────────────────────────
def attribution(weights: pd.Series, betas: pd.DataFrame) -> pd.DataFrame:
    """Each holding's contribution to each portfolio exposure: weight x beta.

    Cash and holdings without betas contribute 0 (cash has zero beta).
    """
    return betas.mul(weights.reindex(betas.index).fillna(0.0), axis=0)


def portfolio_exposures(weights: pd.Series, betas: pd.DataFrame) -> pd.Series:
    """Portfolio beta per factor = sum over holdings of weight x beta."""
    return attribution(weights, betas).sum()


def synthetic_portfolio_returns(weights: pd.Series, excess_returns: pd.DataFrame) -> pd.Series:
    """Today's weights applied to the holdings' return history: sum(weight x excess return).

    Cash has zero excess return, so it only dilutes. Uses dates where every holding has a return.
    """
    held = [holding for holding in weights.index if holding in excess_returns.columns]
    returns = excess_returns[held].dropna()
    return returns @ weights[held]
