"""Run the whole analysis end to end. The single entry point for any UI (CLI, Streamlit, web).

Loads positions, prices and factors, prepares returns, orthogonalizes sector-type factors,
regresses each holding, and rolls the results up into portfolio exposures. No display code.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from src.config import load_factor_registry, load_settings, load_ticker_map
from src.data.factors import (FactorDataSources, build_factor_returns, estimated_after, factor_input_tickers,
                              resolve_specs, select_factors)
from src.data.positions import load_positions
from src.data.prices import get_closes, get_fx_per_usd, get_usd_closes, listing_currency
from src.data.returns import daily_returns_frame, excess_returns, to_weekly
from src.models.collinearity import CollinearityReport, diagnose
from src.models.exposures import (HoldingRegression, attribution, beta_table, compute_weights,
                                  currency_exposure, portfolio_exposures, regress_holdings, synthetic_portfolio_returns,
                                  window_dates)
from src.models.options import option_exposures
from src.models.orthogonalize import orthogonalization_targets, residualize
from src.models.regression import RegressionResult, RegressionSpec, rolling_betas, run_regression
from src.models.risk import (CorrelatedCluster, cluster_order, correlated_clusters, correlation_matrix,
                             opposite_pairs, rolling_correlation)


@dataclass
class FactorSetup:
    factors: pd.DataFrame              # daily factor returns (raw: orthogonalization is per window)
    risk_free: pd.Series               # daily risk-free rate for this mode
    mode: str
    model: str
    dropped: list[str]                 # no data in this mode (e.g. CMA/STREV in etf mode)
    orthogonalized: dict[str, list[str]]  # {sector-type factor: academic factors it's residualized on}
    estimated_after: dict[str, pd.Timestamp]  # hybrid: factor -> last real date (later = ETF estimate)

    @property
    def last_date(self) -> pd.Timestamp:
        return self.factors.dropna().index.max()


def load_factor_setup(model: str | None = None, mode: str | None = None, refresh: bool = False,
                      factor_ids: list[str] | None = None) -> FactorSetup:
    """Factors for a model preset (plus enabled non-preset factors), or an explicit factor_ids list."""
    registry = load_factor_registry()
    model = model or registry["default_model"]
    sources = FactorDataSources(refresh=refresh, registry=registry, mode=mode)
    if factor_ids is None:
        factor_ids = select_factors(registry, model)

    specs, dropped = resolve_specs(registry, factor_ids, sources.mode, sources)
    available = [factor_id for factor_id in factor_ids if factor_id not in dropped]
    factors = build_factor_returns(available, sources)
    targets = orthogonalization_targets(registry, available)
    risk_free_spec = registry["factor_data_modes"][sources.mode]["risk_free"]
    estimated = estimated_after({**specs, "risk-free rate": risk_free_spec}, sources)
    return FactorSetup(factors, sources.risk_free(), sources.mode, model, dropped, targets, estimated)


def prepare_returns(asset_returns: pd.DataFrame, setup: FactorSetup,
                    frequency: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Excess asset returns and factor returns at the chosen frequency, up to the last factor date.

    Asset data after the last factor date is cut first, so a final partial week compares
    like with like.
    """
    factors = setup.factors.dropna()
    asset_returns = asset_returns[asset_returns.index <= factors.index.max()]
    risk_free = setup.risk_free[setup.risk_free.index <= factors.index.max()]
    if frequency == "weekly":
        asset_returns, factors, risk_free = to_weekly(asset_returns), to_weekly(factors), to_weekly(risk_free)
    return excess_returns(asset_returns, risk_free), factors


def window_factors(factors: pd.DataFrame, setup: FactorSetup, spec: RegressionSpec) -> pd.DataFrame:
    """The trailing regression window, with sector-type factors replaced by their residuals.

    Residualizing on exactly these dates is what makes the academic betas independent of
    whether sector factors are on (Frisch-Waugh).
    """
    window = factors.loc[window_dates(factors, spec)]
    return residualize(window, setup.orthogonalized) if setup.orthogonalized else window


@dataclass(frozen=True)
class Ridge:
    penalty: float                     # 0 = off (plain OLS)
    penalized: tuple[str, ...]         # only the orthogonalized factors are shrunk

    @classmethod
    def resolve(cls, use_ridge: bool | None, setup: FactorSetup, settings: dict) -> "Ridge":
        on = settings["ridge"]["enabled"] if use_ridge is None else use_ridge
        return cls(settings["ridge"]["penalty"] if on else 0.0, tuple(setup.orthogonalized))

    @property
    def on(self) -> bool:
        return self.penalty > 0 and bool(self.penalized)


def collinearity_of(factors: pd.DataFrame, settings: dict) -> CollinearityReport:
    limits = settings["collinearity"]
    return diagnose(factors, limits["max_vif"], limits["max_condition_number"])


def factor_diagnostics(model: str | None = None, mode: str | None = None, frequency: str | None = None,
                       factor_ids: list[str] | None = None) -> tuple[FactorSetup, CollinearityReport]:
    """The factor setup and its collinearity in the regression window (no holdings needed)."""
    settings = load_settings()
    frequency = frequency or settings["regression"]["return_frequency"]
    spec = RegressionSpec.from_settings(settings, frequency)
    setup = load_factor_setup(model, mode, factor_ids=factor_ids)
    _excess, factors = prepare_returns(pd.DataFrame(index=setup.factors.index), setup, frequency)
    return setup, collinearity_of(window_factors(factors, setup, spec), settings)


def regression_spec(settings: dict, frequency: str | None, window: int | None) -> tuple[str, RegressionSpec]:
    """The frequency and its regression settings, with an optional window-length override."""
    frequency = frequency or settings["regression"]["return_frequency"]
    spec = RegressionSpec.from_settings(settings, frequency)
    return frequency, (replace(spec, window=window) if window else spec)


# ── Any list of tickers (sanity checks, "what does this ETF look like") ──────
def regress_tickers(tickers: list[str], model: str | None = None, mode: str | None = None,
                    frequency: str | None = None, refresh: bool = False,
                    factor_ids: list[str] | None = None, ridge: bool | None = None,
                    window: int | None = None) -> dict[str, RegressionResult]:
    """Factor regression for each ticker on the trailing window. Tickers are assumed USD-priced."""
    settings = load_settings()
    frequency, spec = regression_spec(settings, frequency, window)
    setup = load_factor_setup(model, mode, refresh, factor_ids)
    ridge_settings = Ridge.resolve(ridge, setup, settings)

    closes, failed = get_closes(tickers, refresh)
    if failed:
        raise ValueError(f"No price data for: {failed}")
    excess, factors = prepare_returns(daily_returns_frame(closes), setup, frequency)
    regressions = regress_holdings(excess, window_factors(factors, setup, spec), spec, holdings=list(tickers),
                                   ridge_penalty=ridge_settings.penalty, penalized=ridge_settings.penalized)
    return {ticker: r.result for ticker, r in regressions.items() if r.result is not None}


# ── The portfolio ────────────────────────────────────────────────────────────
@dataclass
class PortfolioAnalysis:
    model: str
    mode: str
    frequency: str
    last_factor_date: pd.Timestamp
    dropped_factors: list[str]
    orthogonalized: dict[str, list[str]]        # sector-type factor -> what it's residualized on
    ridge: Ridge
    collinearity: CollinearityReport            # of the factors in the regression window
    weights: pd.DataFrame                       # per holding: market value (base ccy), weight, ...
    holdings: dict[str, HoldingRegression]      # per non-cash holding: status, note, result
    exposures: pd.Series                        # portfolio beta per factor (weighted sum)
    attribution: pd.DataFrame                   # holdings x factors: weight x beta
    portfolio: RegressionResult | None          # regression of the synthetic portfolio
    portfolio_alpha: float                      # weighted sum of holding alphas (annualized)
    rolling_exposures: pd.DataFrame             # synthetic portfolio's rolling betas
    currency_exposure: pd.Series                # % of NLV by currency (USD share = unhedged USD)
    spec: RegressionSpec                        # settings actually used (incl. window override)
    excess_returns: pd.DataFrame                # prepared excess returns (holdings + proxies)
    factor_returns: pd.DataFrame                # prepared raw factor returns (full history)
    regression_factors: pd.DataFrame            # the window's factors, sectors orthogonalized
    circular_holdings: dict[str, list[str]]     # holding -> factors built from that same ticker
    positions: pd.DataFrame                     # the positions table the analysis ran on
    daily_factor_returns: pd.DataFrame          # raw daily factor returns, full history (stress replays)
    proxies: dict[str, str]                     # holding -> assigned short-history proxy ticker
    estimated_after: dict[str, pd.Timestamp]    # hybrid: factor -> last real date (later = ETF estimate)
    options: pd.DataFrame                       # per option: implied vol, delta (+ source), equivalent shares
    positions_source: str                       # "csv" or "flex"
    failed_prices: dict[str, str] = field(default_factory=dict)

    @property
    def nlv(self) -> float:
        """Net liquidation value in the base currency (market values incl. option premiums and cash)."""
        return float(self.weights["market_value"].sum())

    @property
    def uncovered_weight(self) -> float:
        """Weight of non-cash holdings with no betas (no price data, or too little history)."""
        non_cash = self.weights[~self.weights["is_cash"]]
        regressed = [h for h, r in self.holdings.items() if r.result is not None]
        return non_cash.loc[~non_cash.index.isin(regressed), "weight"].fillna(0).sum()


def price_divisor(ticker: str) -> float:
    """100 for tickers quoted in a minor unit (pence, cents), else 1. Unknown -> 1."""
    try:
        return listing_currency(ticker)[1]
    except Exception:  # no metadata: assume the quote is in the major currency
        return 1.0


def latest_risk_free_rate(refresh: bool) -> float:
    """Latest 13-week T-bill yield as a continuously compounded annual rate (for option pricing)."""
    annual = get_closes(["^IRX"], refresh)[0]["^IRX"].dropna().iloc[-1] / 100.0
    return float(np.log1p(annual))


def latest_weights(positions: pd.DataFrame, base_currency: str,
                   refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weights from the latest local-currency closes and today's FX rates, plus the options table.

    Options are delta-adjusted (see src/models/options.py).
    """
    tickers = list(positions.loc[~positions["is_cash"], "ticker"])
    local_closes, _failed = get_closes(tickers, refresh)
    # Latest close in the major currency: London quotes in pence, so divide by 100 there.
    last_price = {ticker: local_closes[ticker].dropna().iloc[-1] / price_divisor(ticker)
                  for ticker in local_closes.columns}

    options = pd.DataFrame()
    if positions["is_option"].any():
        options = option_exposures(positions[positions["is_option"]], last_price, latest_risk_free_rate(refresh),
                                   pd.Timestamp.today().normalize())

    currencies = set(positions["currency"]) | {base_currency}
    units_per_usd = {currency: 1.0 if currency == "USD" else get_fx_per_usd(currency, refresh).dropna().iloc[-1]
                     for currency in currencies}
    option_shares = options["equivalent_shares"] if not options.empty else None
    return compute_weights(positions, last_price, units_per_usd, base_currency, option_shares), options


def analyze_portfolio(model: str | None = None, mode: str | None = None, frequency: str | None = None,
                      positions: pd.DataFrame | None = None, refresh: bool = False,
                      factor_ids: list[str] | None = None, ridge: bool | None = None,
                      window: int | None = None, positions_source: str | None = None) -> PortfolioAnalysis:
    settings = load_settings()
    frequency, spec = regression_spec(settings, frequency, window)
    setup = load_factor_setup(model, mode, refresh, factor_ids)
    ridge_settings = Ridge.resolve(ridge, setup, settings)
    positions_source = positions_source or settings.get("positions_source", "csv")
    positions = load_positions(positions_source, refresh) if positions is None else positions

    weights, options = latest_weights(positions, settings["base_currency"], refresh)

    # Proxies for short histories are keyed by IBKR symbol in the config; map them to tickers.
    proxy_by_symbol = load_ticker_map().get("short_history_proxies") or {}
    proxies = {ticker: proxy_by_symbol[symbol]
               for symbol, ticker in zip(positions["symbol"], positions["ticker"]) if symbol in proxy_by_symbol}

    usd_closes, failed = get_usd_closes(positions, refresh)
    proxy_closes, proxy_failed = get_closes(list(set(proxies.values())), refresh)  # proxies: USD-listed
    failed.update(proxy_failed)
    all_closes = pd.concat([usd_closes, proxy_closes.drop(columns=usd_closes.columns, errors="ignore")],
                           axis=1, sort=True)
    excess, factors = prepare_returns(daily_returns_frame(all_closes), setup, frequency)
    regression_factors = window_factors(factors, setup, spec)

    holdings = [ticker for ticker in weights.index[~weights["is_cash"]] if ticker in usd_closes.columns]
    regressions = regress_holdings(excess, regression_factors, spec, proxies, holdings,
                                   ridge_settings.penalty, ridge_settings.penalized)

    betas = beta_table(regressions)
    weight = weights["weight"]
    alphas = pd.Series({h: r.result.alpha for h, r in regressions.items() if r.result is not None})

    # The synthetic portfolio: each regressed holding's returns (or its proxy's) at today's weight.
    effective = pd.DataFrame({h: excess[r.used] for h, r in regressions.items() if r.used is not None})
    synthetic = synthetic_portfolio_returns(weight, effective)
    portfolio = (run_regression(synthetic, regression_factors, spec, ridge_settings.penalty, ridge_settings.penalized)
                 if len(synthetic) else None)

    # Rolling exposures: orthogonalize inside every window, so academic lines don't move with toggles.
    rolling = rolling_betas(synthetic, factors, spec.rolling_window, setup.orthogonalized,
                            ridge_settings.penalty, ridge_settings.penalized)

    return PortfolioAnalysis(
        model=setup.model, mode=setup.mode, frequency=frequency,
        last_factor_date=setup.last_date,
        dropped_factors=setup.dropped, orthogonalized=setup.orthogonalized,
        ridge=ridge_settings, collinearity=collinearity_of(regression_factors, settings),
        weights=weights, holdings=regressions,
        exposures=portfolio_exposures(weight, betas),
        attribution=attribution(weight, betas),
        portfolio=portfolio,
        portfolio_alpha=float((alphas * weight.reindex(alphas.index)).sum()),
        rolling_exposures=rolling,
        currency_exposure=currency_exposure(weights),
        spec=spec,
        excess_returns=excess,
        factor_returns=factors,
        regression_factors=regression_factors,
        circular_holdings=circular_holdings(holdings, list(setup.factors.columns), setup.mode),
        positions=positions,
        daily_factor_returns=setup.factors,
        proxies=proxies,
        estimated_after=setup.estimated_after,
        options=options,
        positions_source=positions_source,
        failed_prices=failed,
    )


def circular_holdings(holdings: list[str], factor_ids: list[str], mode: str) -> dict[str, list[str]]:
    """Holdings that are themselves an input to an active factor (e.g. holding XLU with an XLU factor).

    Their regression is partly circular: R^2 near 1 says nothing about diversification.
    """
    inputs = factor_input_tickers(load_factor_registry(), factor_ids, mode)
    return {holding: inputs[holding] for holding in holdings if holding in inputs}


# ── Correlations (Phase 5) ───────────────────────────────────────────────────
def effective_returns(analysis: "PortfolioAnalysis") -> pd.DataFrame:
    """Each regressed holding's excess returns (its proxy's, if it uses one), full history."""
    return pd.DataFrame({h: analysis.excess_returns[r.used]
                         for h, r in analysis.holdings.items() if r.used is not None})


def residual_returns(analysis: "PortfolioAnalysis") -> pd.DataFrame:
    """What's left of each holding's return in the window after its factor exposures.

    residual = excess return - (alpha + sum of beta x factor). Correlated residuals mean a shared
    risk the factor model doesn't capture.
    """
    factors = analysis.regression_factors
    returns = effective_returns(analysis).reindex(factors.index)
    residuals = {}
    for holding, regression in analysis.holdings.items():
        if regression.result is None:
            continue
        result = regression.result
        fitted = result.alpha / analysis.spec.periods_per_year + factors[result.betas.index] @ result.betas
        residuals[holding] = returns[holding] - fitted
    return pd.DataFrame(residuals)


@dataclass
class CorrelationView:
    kind: str                                   # "total" or "residual"
    holdings: pd.DataFrame                      # holdings x holdings, in clustered order
    holdings_vs_factors: pd.DataFrame           # holdings (same order) x factors, total returns
    clusters: list[CorrelatedCluster]           # groups that behave like one position
    opposite_pairs: list[tuple[str, str, float]]  # pairs that partly hedge each other (corr <= -threshold)
    threshold: float
    excluded: list[str]                         # holdings without usable returns
    n_obs: int                                  # dates in the window


def correlation_view(analysis: "PortfolioAnalysis", kind: str = "total") -> CorrelationView:
    """Correlations over the regression window, clustered, with concentration flags.

    total:    raw co-movement (dominated by the market)
    residual: co-movement left after each holding's factor exposures (hidden shared risk)
    The holdings-vs-factors block always uses total returns (residuals are uncorrelated with the
    factors by construction) and the same orthogonalized factors as the regression.
    """
    settings = load_settings()["correlation"]
    window = analysis.regression_factors.index
    total = effective_returns(analysis).reindex(window)
    returns = residual_returns(analysis) if kind == "residual" else total

    corr = correlation_matrix(returns, min_periods=analysis.spec.absolute_min_observations)
    order = cluster_order(corr)
    # Column by column: a holding can share its name with a factor (holding XLU, factor XLU).
    with_factors = pd.DataFrame({factor: total.corrwith(analysis.regression_factors[factor])
                                 for factor in analysis.regression_factors.columns})
    threshold = settings[f"cluster_threshold_{kind}"]
    return CorrelationView(
        kind=kind,
        holdings=corr.loc[order, order],
        holdings_vs_factors=with_factors.loc[order],
        clusters=correlated_clusters(corr, analysis.weights["weight"], threshold),
        opposite_pairs=opposite_pairs(corr, threshold),
        threshold=threshold,
        excluded=[h for h, r in analysis.holdings.items() if r.used is None],
        n_obs=len(window),
    )


def pair_rolling_correlation(analysis: "PortfolioAnalysis", first: str, second: str) -> pd.Series:
    """Rolling correlation of two holdings' total returns over the rolling-beta window."""
    returns = effective_returns(analysis)
    return rolling_correlation(returns[first], returns[second], analysis.spec.rolling_window)


def holding_rolling_betas(analysis: PortfolioAnalysis, holding: str) -> pd.DataFrame:
    """Rolling betas for one holding (or the proxy it uses), same settings as the portfolio's."""
    regression = analysis.holdings[holding]
    if regression.used is None:
        return pd.DataFrame(columns=analysis.factor_returns.columns)
    return rolling_betas(analysis.excess_returns[regression.used], analysis.factor_returns,
                         analysis.spec.rolling_window, analysis.orthogonalized,
                         analysis.ridge.penalty, analysis.ridge.penalized)
