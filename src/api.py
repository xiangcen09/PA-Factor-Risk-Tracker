"""Read-only JSON API over the engine, for a future web front end. No calculations here.

    uv run uvicorn src.api:app --host 127.0.0.1 --port 8600
    Interactive docs: http://127.0.0.1:8600/docs

GET endpoints only. Every endpoint takes the same settings as the dashboard (all optional;
defaults come from config/). Results are cached per settings and per day.
This API never places, modifies or cancels orders.
"""

import json
from dataclasses import asdict
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from src.config import load_factor_registry, load_settings
from src.models.analysis import (PortfolioAnalysis, analyze_portfolio, correlation_view, holding_rolling_betas)
from src.models.regression import RegressionResult
from src.models.risk_report import build_risk_report, run_stress_tests
from src.models.tables import PORTFOLIO_ROW, holdings_overview, regression_tables

app = FastAPI(title="Portfolio Factor Risk API", version="0.1.0",
              description="Read-only factor-risk analysis of the portfolio. Never places orders.")


# ── JSON helpers (pandas -> plain JSON; NaN -> null; dates -> ISO strings) ───
def frame(table: pd.DataFrame) -> dict:
    return json.loads(table.to_json(orient="split", date_format="iso", default_handler=str))


def series(values: pd.Series) -> dict:
    return json.loads(values.to_json(date_format="iso", default_handler=str))


def regression(result: RegressionResult | None) -> dict | None:
    if result is None:
        return None
    return {"alpha": result.alpha, "alpha_t": result.alpha_t, "betas": series(result.betas),
            "t_stats": series(result.t_stats), "r_squared": result.r_squared, "n_obs": result.n_obs,
            "start": result.start.isoformat(), "end": result.end.isoformat(), "method": result.method}


def date(value) -> str | None:
    return None if value is None or pd.isna(value) else pd.Timestamp(value).date().isoformat()


# ── Settings shared by every endpoint ────────────────────────────────────────
def validated(model, factor_data, frequency, positions) -> None:
    registry = load_factor_registry()
    checks = [(model, registry["models"], "model"), (factor_data, registry["factor_data_modes"], "factor_data"),
              (frequency, ["daily", "weekly"], "frequency"), (positions, ["csv", "flex"], "positions")]
    for value, allowed, name in checks:
        if value is not None and value not in allowed:
            raise HTTPException(400, f"{name} must be one of {sorted(allowed)}")


@lru_cache(maxsize=32)
def cached_analysis(model, factor_data, frequency, factors: tuple | None, ridge, window, positions,
                    day: str) -> PortfolioAnalysis:
    # `day` is part of the cache key so results refresh with the next day's prices.
    return analyze_portfolio(model=model, mode=factor_data, frequency=frequency,
                             factor_ids=list(factors) if factors else None, ridge=ridge, window=window,
                             positions_source=positions)


def get_analysis(model, factor_data, frequency, factors, ridge, window, positions) -> PortfolioAnalysis:
    validated(model, factor_data, frequency, positions)
    try:
        return cached_analysis(model, factor_data, frequency, tuple(factors) if factors else None, ridge, window,
                               positions, pd.Timestamp.today().date().isoformat())
    except (ValueError, KeyError) as error:
        raise HTTPException(422, f"The analysis could not run: {error}") from None


SETTINGS_DOC = ("model, factor_data (french | etf | hybrid), frequency (daily | weekly), factors (repeat to "
                "pick factor ids), ridge, window, positions (csv | flex)")


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/settings")
def available_settings() -> dict:
    """What can be chosen, and the defaults."""
    registry, settings = load_factor_registry(), load_settings()
    return {
        "models": registry["models"], "default_model": registry["default_model"],
        "factor_data_modes": {name: mode["label"] for name, mode in registry["factor_data_modes"].items()},
        "default_factor_data": registry["default_factor_data"],
        "factors": {fid: {"name": spec["name"], "group": spec["group"], "enabled": bool(spec.get("enabled"))}
                    for fid, spec in registry["factors"].items()},
        "frequencies": ["daily", "weekly"], "default_frequency": settings["regression"]["return_frequency"],
        "positions_sources": ["csv", "flex"], "default_positions": settings.get("positions_source", "csv"),
    }


@app.get("/analysis", description=f"Holdings, regressions, exposures and attribution. Settings: {SETTINGS_DOC}")
def analysis_endpoint(model: str | None = None, factor_data: str | None = None, frequency: str | None = None,
                      factors: list[str] | None = Query(None), ridge: bool | None = None,
                      window: int | None = Query(None, ge=20, le=2000), positions: str | None = None) -> dict:
    a = get_analysis(model, factor_data, frequency, factors, ridge, window, positions)
    tables = regression_tables(a)
    return {
        "settings": {"model": a.model, "factor_data": a.mode, "frequency": a.frequency, "window": a.spec.window,
                     "ridge": a.ridge.on, "positions": a.positions_source},
        "last_factor_date": date(a.last_factor_date),
        "dropped_factors": a.dropped_factors,
        "estimated_after": {factor: date(day) for factor, day in a.estimated_after.items()},
        "orthogonalized": a.orthogonalized,
        "nlv": a.nlv,
        "uncovered_weight": a.uncovered_weight,
        "currency_exposure": series(a.currency_exposure),
        "holdings": frame(holdings_overview(a)),
        "options": frame(a.options) if not a.options.empty else None,
        "betas": frame(tables["betas"]), "t_stats": frame(tables["t_stats"]), "summary": frame(tables["summary"]),
        "portfolio_regression": regression(a.portfolio),
        "exposures": series(a.exposures),
        "attribution": frame(a.attribution),
        "collinearity": {"condition_number": a.collinearity.condition_number, "vifs": series(a.collinearity.vifs),
                         "is_high": a.collinearity.is_high},
        "circular_holdings": a.circular_holdings,
        "flags": {h: {"status": r.status, "note": r.note} for h, r in a.holdings.items() if r.status != "ok"},
        "failed_prices": a.failed_prices,
    }


@app.get("/rolling", description=f"Rolling betas for the portfolio or one holding. Settings: {SETTINGS_DOC}")
def rolling_endpoint(holding: str = PORTFOLIO_ROW, model: str | None = None, factor_data: str | None = None,
                     frequency: str | None = None, factors: list[str] | None = Query(None),
                     ridge: bool | None = None, window: int | None = Query(None, ge=20, le=2000),
                     positions: str | None = None) -> dict:
    a = get_analysis(model, factor_data, frequency, factors, ridge, window, positions)
    if holding != PORTFOLIO_ROW and holding not in a.holdings:
        raise HTTPException(404, f"Unknown holding {holding!r}; choose from {[PORTFOLIO_ROW, *a.holdings]}")
    rolling = a.rolling_exposures if holding == PORTFOLIO_ROW else holding_rolling_betas(a, holding)
    return {"holding": holding, "window": a.spec.rolling_window, "betas": frame(rolling.dropna())}


@app.get("/correlations", description=f"Correlation matrices and concentration flags. Settings: {SETTINGS_DOC}")
def correlations_endpoint(kind: str = "total", model: str | None = None, factor_data: str | None = None,
                          frequency: str | None = None, factors: list[str] | None = Query(None),
                          ridge: bool | None = None, window: int | None = Query(None, ge=20, le=2000),
                          positions: str | None = None) -> dict:
    if kind not in ("total", "residual"):
        raise HTTPException(400, "kind must be 'total' or 'residual'")
    view = correlation_view(get_analysis(model, factor_data, frequency, factors, ridge, window, positions), kind)
    return {"kind": view.kind, "threshold": view.threshold, "n_obs": view.n_obs, "excluded": view.excluded,
            "holdings": frame(view.holdings), "holdings_vs_factors": frame(view.holdings_vs_factors),
            "clusters": [asdict(cluster) for cluster in view.clusters],
            "opposite_pairs": [{"first": a, "second": b, "correlation": c} for a, b, c in view.opposite_pairs]}


@app.get("/risk", description=f"Risk decomposition, effective bets, FX risk. Settings: {SETTINGS_DOC}")
def risk_endpoint(model: str | None = None, factor_data: str | None = None, frequency: str | None = None,
                  factors: list[str] | None = Query(None), ridge: bool | None = None,
                  window: int | None = Query(None, ge=20, le=2000), positions: str | None = None) -> dict:
    report = build_risk_report(get_analysis(model, factor_data, frequency, factors, ridge, window, positions))
    split, fx = report.decomposition, report.fx
    return {
        "base_currency": report.base_currency, "nlv": report.nlv,
        "decomposition": None if split is None else {
            "volatility": split.total_vol, "factor_share": split.factor_share, "specific_share": split.specific_share,
            "contributions": series(split.contributions),
            "window": [date(day) for day in report.decomposition_window]},
        "holding_risk": series(report.holding_risk), "holding_weight": series(report.holding_weight),
        "effective_bets": {"by_weight": report.effective_bets_weight, "by_risk": report.effective_bets_risk},
        "exposure": {"gross": report.gross_exposure, "net": report.net_exposure,
                     "beta_adjusted": report.beta_adjusted_exposure, "market_factor": report.market_factor},
        "fx": None if fx is None else {
            "base_volatility": fx.base_vol, "fx_neutral_volatility": fx.fx_neutral_vol,
            "contributions": series(fx.contributions), "base_return": fx.base_return,
            "fx_neutral_return": fx.fx_neutral_return, "window": [date(day) for day in report.fx_window]},
    }


@app.get("/stress", description=f"Historical stress replays with today's weights. Settings: {SETTINGS_DOC}")
def stress_endpoint(model: str | None = None, factor_data: str | None = None, frequency: str | None = None,
                    factors: list[str] | None = Query(None), ridge: bool | None = None,
                    window: int | None = Query(None, ge=20, le=2000), positions: str | None = None) -> list[dict]:
    results = run_stress_tests(get_analysis(model, factor_data, frequency, factors, ridge, window, positions))
    return [{"key": s.key, "name": s.name, "note": s.note, "start": date(s.start), "end": date(s.end),
             "actual_base": s.actual_base, "actual_usd": s.actual_usd, "implied_base": s.implied_base,
             "implied_usd": s.implied_usd, "filled_in": s.filled_in, "missing": s.missing,
             "holdings": frame(s.holdings)} for s in results]
