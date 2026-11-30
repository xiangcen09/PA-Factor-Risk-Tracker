"""Re-download all data into the cache and print a coverage summary.

    uv run python -m src.data.refresh                     # re-download everything, then summarize
    uv run python -m src.data.refresh --cached            # just summarize what's already cached
    uv run python -m src.data.refresh --factor-data etf   # summarize using ETF proxy factors
"""

import argparse

import pandas as pd

from src.config import load_factor_registry, load_ticker_map
from src.data.factors import (FactorDataSources, build_factor_returns, proxy_quality,
                              resolve_specs, select_factors)
from src.data.positions import load_positions
from src.data.prices import get_closes, get_usd_closes


def coverage_table(frame: pd.DataFrame, regression_dates: pd.Index) -> pd.DataFrame:
    """First/last date and day counts per column, incl. days that overlap the factor data."""
    rows = {}
    for column in frame.columns:
        dates = frame[column].dropna().index
        rows[column] = {
            "first": dates.min().date() if len(dates) else None,
            "last": dates.max().date() if len(dates) else None,
            "days": len(dates),
            # Price days that also have every enabled factor = what a regression can use.
            "days_with_factors": len(dates.intersection(regression_dates)),
        }
    return pd.DataFrame(rows).T


def refresh_all_data(positions: pd.DataFrame | None = None, positions_source: str | None = None) -> dict[str, str]:
    """Re-download everything the analysis can use; return {item: error} for anything that failed.

    Covers every factor in the registry (enabled or not, in every factor data mode, so any
    dashboard toggle works from cache), the holdings, their FX rates, and short-history proxies.
    Each ticker / French file is downloaded once per run.
    """
    registry = load_factor_registry()
    failed: dict[str, str] = {}
    downloaded: set[str] = set()
    for mode in registry["factor_data_modes"]:
        sources = FactorDataSources(refresh=True, registry=registry, mode=mode, already_refreshed=downloaded)
        for factor_id in registry["factors"]:
            try:
                build_factor_returns([factor_id], sources)
            except Exception as error:
                failed[f"factor {factor_id} ({mode})"] = str(error)

    if positions is None:
        try:
            positions = load_positions(positions_source, refresh=True)  # a Flex source re-downloads the statement
        except ValueError as error:  # e.g. Flex not set up yet: still refresh everything else
            failed["positions"] = str(error)
            return failed
    _closes, price_failures = get_usd_closes(positions, refresh=True)
    failed.update(price_failures)
    proxies = list((load_ticker_map().get("short_history_proxies") or {}).values())
    _proxy_closes, proxy_failures = get_closes(proxies, refresh=True)
    failed.update(proxy_failures)
    return failed


def main(refresh: bool, mode: str) -> None:
    registry = load_factor_registry()
    if refresh:
        print("Downloading...")
        for item, error in refresh_all_data().items():
            print(f"  failed: {item}: {error}")
    else:
        print("Using cached data only.")

    # Build both modes from cache: the chosen one for the summary, the other for proxy quality.
    all_sources = {name: FactorDataSources(registry=registry, mode=name)
                   for name in registry["factor_data_modes"]}
    sources = all_sources[mode]
    factor_ids = select_factors(registry)
    factors = build_factor_returns(factor_ids, sources)
    _specs, dropped = resolve_specs(registry, factor_ids, mode, sources)
    factor_dates = factors.dropna().index  # dates where every enabled factor has a value

    positions = load_positions()
    usd_closes, failed = get_usd_closes(positions)

    print(f"\nFactor data: {registry['factor_data_modes'][mode]['label']}")
    if dropped:
        print(f"Dropped in this mode (no ETF proxy): {', '.join(dropped)}")
    last_french = all_sources["french"].risk_free().dropna().index.max().date()
    print(f"Last available Ken French date: {last_french}  (French data lags 1-3 months)")
    print(f"Enabled factors: {len(factors.columns)}  |  "
          f"dates with all factors: {factor_dates.min().date()} to {factor_dates.max().date()}")

    print("\nFactor coverage:")
    print(coverage_table(factors, factor_dates).to_string())

    print("\nHolding coverage (USD prices):")
    print(coverage_table(usd_closes, factor_dates).to_string())

    cash = positions[positions["is_cash"]]
    if len(cash):
        print("\nCash: " + ", ".join(f"{q:,.0f} {c}" for c, q in zip(cash["currency"], cash["quantity"])))

    proxy_modes = [name for name, config in registry["factor_data_modes"].items() if config.get("proxy_key")]
    for proxy_mode in proxy_modes:
        print(f"\nProxy quality ({proxy_mode} vs. Ken French, daily returns on shared dates):")
        print(proxy_quality(all_sources["french"], all_sources[proxy_mode]).to_string())
        print("  corr near 1 = good stand-in. vol_ratio < 1 = diluted proxy, so its betas run larger.")

    if failed:
        print("\nWARNING - no price data for:")
        for ticker, error in failed.items():
            print(f"  {ticker}: {error}")


if __name__ == "__main__":
    modes = list(load_factor_registry()["factor_data_modes"])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cached", action="store_true", help="don't download; summarize the cache")
    parser.add_argument("--factor-data", choices=modes, default=load_factor_registry()["default_factor_data"],
                        help="factor data mode for the summary")
    args = parser.parse_args()
    main(refresh=not args.cached, mode=args.factor_data)
