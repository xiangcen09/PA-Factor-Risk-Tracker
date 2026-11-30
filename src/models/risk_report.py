"""Phase 6: where the risk comes from, how many real bets, currency risk in CAD terms, stress replays.

Builds on a PortfolioAnalysis (src/models/analysis.py). No display code.
"""

from dataclasses import dataclass

import pandas as pd

from src.config import load_factor_registry, load_settings, load_stress_scenarios
from src.data.prices import get_closes, get_fx_per_usd, get_usd_closes
from src.models.analysis import PortfolioAnalysis, effective_returns
from src.models.exposures import synthetic_portfolio_returns
from src.models.orthogonalize import residualization_coefficients, to_raw_betas
from src.models.risk import (FxDecomposition, VarianceDecomposition, effective_bets_by_risk,
                             effective_bets_by_weight, fx_decomposition, risk_contributions,
                             variance_decomposition)
from src.models.stress import compounded, period_return, to_base


# ── Exchange rates ───────────────────────────────────────────────────────────
def units_per_usd(currency: str) -> pd.Series | None:
    """Daily units of `currency` per 1 USD (None for USD itself, which is always 1)."""
    return None if currency == "USD" else get_fx_per_usd(currency)


def base_per_unit(currency: str, base: str) -> pd.Series | None:
    """Daily base-currency value of 1 unit of `currency` (None if it is the base currency).

    = (base per USD) / (currency per USD), e.g. CAD per USD for a USD holding with CAD base.
    """
    if currency == base:
        return None
    base_rate, currency_rate = units_per_usd(base), units_per_usd(currency)
    if currency_rate is None:
        return base_rate
    if base_rate is None:
        return 1.0 / currency_rate
    both = pd.concat([base_rate, currency_rate], axis=1, keys=["b", "c"], sort=True).ffill().dropna()
    return both["b"] / both["c"]


def on_dates(series: pd.Series, dates: pd.Index) -> pd.Series:
    """Series values on `dates`, carrying the last quote forward over gaps."""
    return series.reindex(series.index.union(dates)).ffill().reindex(dates)


# ── Risk report ──────────────────────────────────────────────────────────────
@dataclass
class RiskReport:
    base_currency: str
    nlv: float
    decomposition: VarianceDecomposition | None   # factor vs specific (regression window)
    holding_risk: pd.Series                      # each holding's share of variance
    holding_weight: pd.Series                    # the same holdings' weights, for comparison
    effective_bets_weight: float
    effective_bets_risk: float
    gross_exposure: float                        # sum of |weights| of non-cash holdings
    net_exposure: float                          # sum of weights of non-cash holdings
    market_factor: str | None
    beta_adjusted_exposure: float | None         # market beta x NLV, in the base currency
    fx: FxDecomposition | None                   # base-currency vs FX-neutral (to latest prices)
    fx_window: tuple[pd.Timestamp, pd.Timestamp] | None
    decomposition_window: tuple[pd.Timestamp, pd.Timestamp]


def build_risk_report(analysis: PortfolioAnalysis) -> RiskReport:
    settings, registry = load_settings(), load_factor_registry()
    base = settings["base_currency"]
    weight = analysis.weights["weight"]
    window = analysis.regression_factors.index
    returns = effective_returns(analysis).reindex(window)

    decomposition = None
    if analysis.portfolio is not None:
        synthetic = synthetic_portfolio_returns(weight, returns)
        decomposition = variance_decomposition(synthetic, analysis.regression_factors, analysis.portfolio.betas,
                                               analysis.spec.periods_per_year)

    complete = returns.dropna()
    holding_weight = weight.reindex(complete.columns)
    non_cash = weight[~analysis.weights["is_cash"]].dropna()
    nlv = float(analysis.weights["market_value"].sum())
    market = registry.get("market_factor")
    beta_adjusted = float(analysis.exposures[market] * nlv) if market in analysis.exposures.index else None

    fx, fx_window = currency_risk(analysis, base)
    return RiskReport(
        base_currency=base, nlv=nlv, decomposition=decomposition,
        holding_risk=risk_contributions(complete, holding_weight).sort_values(ascending=False),
        holding_weight=holding_weight,
        effective_bets_weight=effective_bets_by_weight(non_cash),
        effective_bets_risk=effective_bets_by_risk(complete.cov(), holding_weight),
        gross_exposure=float(non_cash.abs().sum()), net_exposure=float(non_cash.sum()),
        market_factor=market if beta_adjusted is not None else None,
        beta_adjusted_exposure=beta_adjusted,
        fx=fx, fx_window=fx_window,
        decomposition_window=(window.min(), window.max()),
    )


def holding_prices(analysis: PortfolioAnalysis) -> dict[str, tuple[pd.Series, str]]:
    """{holding: (prices in their own currency, currency)}; a proxied holding uses its proxy (USD)."""
    tickers = [h for h, r in analysis.holdings.items() if r.used is not None]
    local, _ = get_closes(tickers)
    proxies, _ = get_closes([r.used for r in analysis.holdings.values() if r.status == "proxy"])
    result = {}
    for holding in tickers:
        regression = analysis.holdings[holding]
        if regression.status == "proxy":
            result[holding] = (proxies[regression.used], "USD")
        elif holding in local:
            result[holding] = (local[holding], analysis.weights.loc[holding, "currency"])
    return result


def currency_risk(analysis: PortfolioAnalysis, base: str):
    """Portfolio returns in the base currency vs. with currency moves removed (FX-neutral).

    Uses today's weights over the same number of periods as the regression window, but ending at
    the latest price date (no factor data needed). Foreign cash only carries the FX move.
    """
    prices = holding_prices(analysis)
    if not prices:
        return None, None
    local = pd.concat({h: p for h, (p, _c) in prices.items()}, axis=1, sort=True).dropna()  # all traded
    if analysis.frequency == "weekly":
        local = local.resample("W-FRI").last().dropna()
    local = local.tail(analysis.spec.window + 1)
    dates = local.index

    weights = analysis.weights
    asset_part = pd.Series(0.0, index=dates[1:])
    fx_part = pd.Series(0.0, index=dates[1:])
    base_part = pd.Series(0.0, index=dates[1:])
    for holding, (_prices, currency) in prices.items():
        w = weights.loc[holding, "weight"]
        r = local[holding].pct_change().iloc[1:]
        rate = base_per_unit(currency, base)
        x = on_dates(rate, dates).pct_change().iloc[1:] if rate is not None else 0.0 * r
        asset_part += w * r
        fx_part += w * x
        base_part += w * ((1 + r) * (1 + x) - 1)
    for holding, row in weights[weights["is_cash"]].iterrows():
        rate = base_per_unit(row["currency"], base)
        if rate is not None:  # base-currency cash doesn't move
            x = on_dates(rate, dates).pct_change().iloc[1:]
            fx_part += row["weight"] * x
            base_part += row["weight"] * x
    split = fx_decomposition(asset_part, fx_part, base_part, analysis.spec.periods_per_year)
    return split, (dates[0], dates[-1])


# ── Stress replays ───────────────────────────────────────────────────────────
@dataclass
class StressResult:
    key: str
    name: str
    note: str
    start: pd.Timestamp
    end: pd.Timestamp
    actual_base: float | None
    actual_usd: float | None
    implied_base: float | None
    implied_usd: float | None
    holdings: pd.DataFrame          # per holding: weight, method, return_usd, return_base, implied_usd
    filled_in: list[str]            # holdings that used their factor-implied return (no history)
    missing: list[str]              # holdings left out (no history and no betas)


def implied_return_function(analysis: PortfolioAnalysis):
    """Returns f(holding, start, end) -> today's betas x the factors' moves in that period (USD)."""
    coefficients = {}
    if analysis.orthogonalized:
        raw_window = analysis.factor_returns.loc[analysis.regression_factors.index]
        coefficients = residualization_coefficients(raw_window, analysis.orthogonalized)
    factors = analysis.daily_factor_returns

    def implied(holding: str, start, end) -> float | None:
        regression = analysis.holdings.get(holding)
        if regression is None or regression.result is None:
            return None
        raw_betas = to_raw_betas(regression.result.betas, coefficients)
        return compounded(factors[raw_betas.index] @ raw_betas, start, end)

    return implied


def run_stress_tests(analysis: PortfolioAnalysis) -> list[StressResult]:
    base = load_settings()["base_currency"]
    usd_closes, _ = get_usd_closes(analysis.positions)
    proxy_closes, _ = get_closes(sorted(set(analysis.proxies.values())))
    implied = implied_return_function(analysis)
    weights = analysis.weights
    usd_to_base_rate = base_per_unit("USD", base)

    results = []
    for key, scenario in load_stress_scenarios().items():
        start, end = pd.Timestamp(scenario["start"]), pd.Timestamp(scenario["end"])
        usd_to_base = period_return(usd_to_base_rate, start, end) if usd_to_base_rate is not None else 0.0

        rows, filled_in, missing = {}, [], []
        for holding, row in weights.iterrows():
            w = row["weight"]
            if pd.isna(w):
                continue
            if row["is_cash"]:
                rate = base_per_unit(row["currency"], base)
                usd_rate = None if row["currency"] == "USD" else 1.0 / units_per_usd(row["currency"])
                r_base = period_return(rate, start, end) if rate is not None else 0.0
                r_usd = period_return(usd_rate, start, end) if usd_rate is not None else 0.0
                rows[holding] = {"weight": w, "method": "cash", "return_usd": r_usd, "return_base": r_base,
                                 "implied_usd": r_usd}
                continue

            proxy = analysis.proxies.get(holding)
            own = period_return(usd_closes[holding], start, end) if holding in usd_closes else None
            via_proxy = (period_return(proxy_closes[proxy], start, end)
                         if proxy is not None and proxy in proxy_closes else None)
            implied_usd = implied(holding, start, end)
            if own is not None:
                method, r_usd = "actual", own
            elif via_proxy is not None:
                method, r_usd = f"proxy: {proxy}", via_proxy
            elif implied_usd is not None:
                method, r_usd = "factor-implied", implied_usd
                filled_in.append(holding)
            else:
                method, r_usd = "unavailable", None
                missing.append(holding)
            rows[holding] = {"weight": w, "method": method, "return_usd": r_usd,
                             "return_base": None if r_usd is None else to_base(r_usd, usd_to_base),
                             "implied_usd": implied_usd}

        table = pd.DataFrame(rows).T
        table["contribution_base"] = table["weight"] * table["return_base"]
        # Factor-implied in the base currency: cash keeps its actual (FX-only) move.
        table["implied_base"] = [
            row["return_base"] if row["method"] == "cash"
            else (None if pd.isna(row["implied_usd"]) else to_base(row["implied_usd"], usd_to_base))
            for _, row in table.iterrows()]
        usable = table[table["method"] != "unavailable"]
        implied_complete = usable["implied_usd"].notna().all()  # False if factor data doesn't reach back
        results.append(StressResult(
            key=key, name=scenario["name"], note=scenario.get("note", ""), start=start, end=end,
            actual_base=float((usable["weight"] * usable["return_base"]).sum()),
            actual_usd=float((usable["weight"] * usable["return_usd"]).sum()),
            implied_base=float((usable["weight"] * usable["implied_base"]).sum()) if implied_complete else None,
            implied_usd=float((usable["weight"] * usable["implied_usd"]).sum()) if implied_complete else None,
            holdings=table, filled_in=filled_in, missing=missing,
        ))
    return results
