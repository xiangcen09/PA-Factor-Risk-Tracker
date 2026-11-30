"""Text report: factor regressions for the portfolio or any tickers. A thin layer over src/models.

    uv run python -m src.report                          # the portfolio in data/positions.csv
    uv run python -m src.report --tickers SPY IWM        # any USD-listed tickers
    uv run python -m src.report --factor-data etf --frequency weekly --model FF3
    uv run python -m src.report --exclude-groups industry   # academic factors only
    uv run python -m src.report --ridge                  # shrink unstable sector betas
"""

import argparse

import numpy as np
import pandas as pd

from src.config import load_factor_registry, load_settings
from src.data.factors import select_factors
from src.models.analysis import analyze_portfolio, factor_diagnostics, regress_tickers
from src.models.collinearity import CollinearityReport
from src.models.regression import RegressionResult, RegressionSpec, significance_stars

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def format_results(results: dict[str, RegressionResult]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sparkline-style tables: betas with stars, and the matching Newey-West t-stats."""
    def t_text(t):
        return "n/a" if np.isnan(t) else f"{t:+.1f}"  # n/a = ridge-penalized beta

    betas, t_stats = {}, {}
    for name, r in results.items():
        betas[name] = {"alpha/yr": f"{r.alpha:+.1%}{significance_stars(r.alpha_t)}",
                       **{f: f"{r.betas[f]:+.2f}{significance_stars(r.t_stats[f])}" for f in r.betas.index},
                       "R2": f"{r.r_squared:.2f}", "n": r.n_obs}
        t_stats[name] = {"alpha/yr": t_text(r.alpha_t), **{f: t_text(r.t_stats[f]) for f in r.t_stats.index}}
    return pd.DataFrame(betas).T, pd.DataFrame(t_stats).T


def print_header(model, mode, frequency, last_date, dropped, orthogonalized, ridge_on, estimated=None) -> None:
    registry, settings = load_factor_registry(), load_settings()
    spec = RegressionSpec.from_settings(settings, frequency)
    unit = "days" if frequency == "daily" else "weeks"
    print(f"Model {model} | {registry['factor_data_modes'][mode]['label']} | {frequency}, "
          f"trailing {spec.window} {unit}, Newey-West {spec.newey_west_lags} lags")
    print(f"Last factor date: {last_date.date()}")
    if dropped:
        print(f"Dropped (no data in this mode): {', '.join(dropped)}")
    if estimated:
        print(f"ESTIMATED from ETF proxies after {min(estimated.values()).date()}: {', '.join(estimated)}")
    if orthogonalized:
        bases = sorted({base for bases in orthogonalized.values() for base in bases})
        print(f"Orthogonalized (residuals vs. {', '.join(bases)}): {', '.join(orthogonalized)}")
    if ridge_on:
        print(f"Ridge ON (penalty {settings['ridge']['penalty']}) for orthogonalized factors: "
              "their betas are shrunk and have no t-stats/stars")
    print("Stars: * |t| >= 1.96, ** |t| >= 2.58\n")


def print_collinearity(report: CollinearityReport) -> None:
    print(f"\nCollinearity: condition number {report.condition_number:.1f} "
          f"(warn > {report.max_condition_number:g}), max VIF {report.vifs.max():.1f} (warn > {report.max_vif:g})")
    if report.is_high:
        worst = ", ".join(f"{factor} {vif:.1f}" for factor, vif in report.high_vifs.items())
        print(f"  WARNING: overlapping factors make these betas unstable. High VIFs: {worst or 'none'}")
        print("  Consider --ridge, or turning some of these factors off.")


def report_tickers(tickers, model, mode, frequency, factor_ids, ridge) -> None:
    results = regress_tickers(tickers, model=model, mode=mode, frequency=frequency,
                              factor_ids=factor_ids, ridge=ridge)
    setup, collinearity = factor_diagnostics(model, mode, frequency, factor_ids)
    ridge_on = any(r.method == "ridge" for r in results.values())
    print_header(setup.model, setup.mode, frequency, setup.last_date, setup.dropped, setup.orthogonalized, ridge_on,
                 setup.estimated_after)
    betas, t_stats = format_results(results)
    print("Betas:")
    print(betas.to_string())
    print("\nt-stats:")
    print(t_stats.to_string())
    print_collinearity(collinearity)


def report_portfolio(model, mode, frequency, factor_ids, ridge, positions_source=None) -> None:
    analysis = analyze_portfolio(model=model, mode=mode, frequency=frequency, factor_ids=factor_ids, ridge=ridge,
                                 positions_source=positions_source)
    print_header(analysis.model, analysis.mode, analysis.frequency, analysis.last_factor_date,
                 analysis.dropped_factors, analysis.orthogonalized, analysis.ridge.on, analysis.estimated_after)

    weights = analysis.weights
    nlv = weights["market_value"].sum()
    print(f"Net liquidation value: {nlv:,.0f} {load_settings()['base_currency']}")

    results = {h: r.result for h, r in analysis.holdings.items() if r.result is not None}
    betas, _t = format_results(results)
    status = pd.Series({h: r.status if r.status != "proxy" else f"proxy:{r.used}"
                        for h, r in analysis.holdings.items()}, name="status")
    table = pd.concat([weights["weight"].map("{:.1%}".format).rename("weight"), status, betas], axis=1)
    print("\nHoldings (betas on USD excess returns):")
    print(table.fillna("").to_string())

    print("\nPortfolio exposures:")
    rows = {"weighted sum of holdings": {f: f"{b:+.2f}" for f, b in analysis.exposures.items()}}
    rows["weighted sum of holdings"]["alpha/yr"] = f"{analysis.portfolio_alpha:+.1%}"
    if analysis.portfolio is not None:
        p_betas, _ = format_results({"synthetic portfolio regression": analysis.portfolio})
        rows.update(p_betas.T.to_dict())
    print(pd.DataFrame(rows).T.fillna("").to_string())

    print("\nAttribution (weight x beta; columns sum to the portfolio exposure):")
    print(analysis.attribution.map("{:+.3f}".format).to_string())

    if not analysis.rolling_exposures.dropna().empty:
        latest = analysis.rolling_exposures.dropna().iloc[-1]
        print(f"\nRolling betas, latest window ending {analysis.rolling_exposures.dropna().index[-1].date()}: "
              + ", ".join(f"{f} {b:+.2f}" for f, b in latest.items()))

    print_collinearity(analysis.collinearity)

    flags = [(h, r.note) for h, r in analysis.holdings.items() if r.status != "ok"]
    if flags or analysis.failed_prices:
        print("\nFLAGS:")
        for holding, note in flags:
            print(f"  {holding}: {note}")
        for ticker, error in analysis.failed_prices.items():
            print(f"  {ticker}: no price data ({error})")
    print(f"\nWeight without betas (excl. cash): {analysis.uncovered_weight:.1%}")


if __name__ == "__main__":
    registry, settings = load_factor_registry(), load_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="+", help="regress these tickers instead of the portfolio")
    parser.add_argument("--model", choices=list(registry["models"]), default=registry["default_model"])
    parser.add_argument("--factor-data", choices=list(registry["factor_data_modes"]),
                        default=registry["default_factor_data"])
    parser.add_argument("--frequency", choices=["daily", "weekly"],
                        default=settings["regression"]["return_frequency"])
    parser.add_argument("--exclude-groups", nargs="+", choices=list(registry["groups"]), default=[],
                        help="turn off every factor in these groups")
    parser.add_argument("--ridge", action=argparse.BooleanOptionalAction, default=None,
                        help="ridge on orthogonalized factors (default: settings.yaml)")
    parser.add_argument("--positions", choices=["csv", "flex"], default=settings.get("positions_source", "csv"),
                        help="positions source (flex = IBKR Flex Query, read-only)")
    args = parser.parse_args()

    factor_ids = [factor_id for factor_id in select_factors(registry, args.model)
                  if registry["factors"][factor_id]["group"] not in args.exclude_groups]
    if args.tickers:
        report_tickers(args.tickers, args.model, args.factor_data, args.frequency, factor_ids, args.ridge)
    else:
        report_portfolio(args.model, args.factor_data, args.frequency, factor_ids, args.ridge, args.positions)
