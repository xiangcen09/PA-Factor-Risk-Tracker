"""Shape analysis results into display-ready tables (numbers only, no formatting or colors).

Any UI (the Streamlit app now, a website later) builds its views from these.
"""

import pandas as pd

from src.models.analysis import PortfolioAnalysis

PORTFOLIO_ROW = "Portfolio"


def holdings_overview(analysis: PortfolioAnalysis) -> pd.DataFrame:
    """One row per holding (incl. cash): symbol, currency, value, weight, status, note."""
    weights = analysis.weights
    status = {h: r.status if r.status != "proxy" else f"proxy: {r.used}" for h, r in analysis.holdings.items()}
    notes = {h: r.note for h, r in analysis.holdings.items()}
    table = pd.DataFrame({
        "symbol": weights["symbol"],
        "currency": weights["currency"],
        "market_value": weights["market_value"],
        "exposure_value": weights["exposure_value"],  # differs from market value only with options
        "weight": weights["weight"],
        "status": [("cash" if is_cash else status.get(h, "no price data"))
                   for h, is_cash in zip(weights.index, weights["is_cash"])],
        "note": [notes.get(h, "") for h in weights.index],
    }, index=weights.index)
    return table.sort_values("weight", ascending=False)


def regression_tables(analysis: PortfolioAnalysis) -> dict[str, pd.DataFrame]:
    """Portfolio row first, then holdings by weight.

    Returns {"betas": rows x factors, "t_stats": rows x factors,
             "summary": rows x [weight, status, alpha, alpha_t, r_squared, n_obs]}.
    """
    results = {}
    if analysis.portfolio is not None:
        results[PORTFOLIO_ROW] = analysis.portfolio
    weight = analysis.weights["weight"]
    regressed = [h for h, r in analysis.holdings.items() if r.result is not None]
    for holding in sorted(regressed, key=lambda h: -weight.get(h, 0)):
        results[holding] = analysis.holdings[holding].result

    betas = pd.DataFrame({name: r.betas for name, r in results.items()}).T
    t_stats = pd.DataFrame({name: r.t_stats for name, r in results.items()}).T
    summary = pd.DataFrame({
        name: {"weight": 1.0 if name == PORTFOLIO_ROW else weight.get(name),
               "status": "" if name == PORTFOLIO_ROW else analysis.holdings[name].status,
               "alpha": r.alpha, "alpha_t": r.alpha_t, "r_squared": r.r_squared, "n_obs": r.n_obs}
        for name, r in results.items()
    }).T
    return {"betas": betas, "t_stats": t_stats, "summary": summary}


def factor_attribution(analysis: PortfolioAnalysis, factor: str) -> pd.Series:
    """Each holding's contribution (weight x beta) to one factor exposure, largest |value| first."""
    contributions = analysis.attribution[factor]
    return contributions.reindex(contributions.abs().sort_values(ascending=False).index)
