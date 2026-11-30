"""Build the factor return matrix from config/factors.yaml (no hardcoded factor lists).

Each factor's `source` says how to turn raw data into a daily return series. Each source type
is written once, generically, so adding a factor of an existing type is a YAML-only change.

Factor data mode (`factor_data_modes` in the YAML) picks Ken French data or ETF proxies.
The mode also decides the risk-free rate, so ETF-based factors are current in ETF mode.
Residualizing industry/theme factors (`orthogonalize: true`) happens later, in Phase 3.
"""

import numpy as np
import pandas as pd

from src.config import load_factor_registry
from src.data.french import get_french_dataset
from src.data.prices import get_close_history
from src.data.returns import daily_returns

TRADING_DAYS_PER_YEAR = 252


class FactorDataSources:
    """Loads the raw data factors are built from, for one factor data mode.

    Remembers what it loaded for the rest of one run, so shared inputs download once.
    """

    def __init__(self, refresh: bool = False, registry: dict | None = None, mode: str | None = None,
                 already_refreshed: set[str] | None = None):
        self.refresh = refresh
        # Shared between instances during one refresh run, so a ticker used by both modes
        # (e.g. the sector ETFs) is downloaded once.
        self.already_refreshed = already_refreshed if already_refreshed is not None else set()
        self.registry = registry or load_factor_registry()
        self.mode = mode or self.registry["default_factor_data"]
        if self.mode not in self.registry["factor_data_modes"]:
            raise ValueError(f"Unknown factor data mode {self.mode!r}. "
                             f"Choose from {sorted(self.registry['factor_data_modes'])}")
        self._french: dict[str, pd.DataFrame] = {}
        self._closes: dict[str, pd.Series] = {}
        self._risk_free: pd.Series | None = None

    def _should_refresh(self, key: str) -> bool:
        if not self.refresh or key in self.already_refreshed:
            return False
        self.already_refreshed.add(key)
        return True

    def french(self, dataset_key: str) -> pd.DataFrame:
        if dataset_key not in self._french:
            refresh = self._should_refresh(f"french:{dataset_key}")
            self._french[dataset_key] = get_french_dataset(dataset_key, refresh)
        return self._french[dataset_key]

    def closes(self, ticker: str) -> pd.Series:
        if ticker not in self._closes:
            self._closes[ticker] = get_close_history(ticker, self._should_refresh(ticker))
        return self._closes[ticker]

    def risk_free(self) -> pd.Series:
        """Daily risk-free rate for this mode (itself just a source spec in the YAML)."""
        if self._risk_free is None:
            spec = self.registry["factor_data_modes"][self.mode]["risk_free"]
            self._risk_free = build_series(spec, self)
        return self._risk_free


# ── Source types: one function each, (spec from YAML, data sources) -> daily series ──
def french_factor(spec: dict, sources) -> pd.Series:
    # Already a long-short (excess) return, so no risk-free adjustment.
    return sources.french(spec["dataset"])[spec["column"]].dropna()


def etf_factor(spec: dict, sources) -> pd.Series:
    # ETF return minus the T-bill rate = its excess return, on the same footing as Mkt-RF.
    # Only dates with both an ETF price and a risk-free value survive.
    return (daily_returns(sources.closes(spec["ticker"])) - sources.risk_free()).dropna()


def etf_spread_factor(spec: dict, sources) -> pd.Series:
    # Long minus short is self-financing (like a French factor), so the risk-free rate cancels out.
    long_leg = daily_returns(sources.closes(spec["long"]))
    short_leg = daily_returns(sources.closes(spec["short"]))
    return (long_leg - short_leg).dropna()


def fx_factor(spec: dict, sources) -> pd.Series:
    # Daily % change in the quoted rate. For CAD=X (CAD per USD), positive = USD strengthened.
    return daily_returns(sources.closes(spec["ticker"]))


def yield_series(spec: dict, sources) -> pd.Series:
    # An annual yield in percent (^IRX = 4.15 means 4.15%/yr) -> the daily rate that compounds
    # to it over 252 trading days, the same convention French uses for RF.
    # Shifted one day: the rate you earn from day t-1 to t is the one quoted at t-1.
    annual = sources.closes(spec["ticker"]).dropna() / 100.0
    daily = (1 + annual) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    return daily.shift(1).dropna()


def splice_series(spec: dict, sources) -> pd.Series:
    # `base` wherever it exists; after its last date, `extension` carries it forward.
    # With `calibrate`, the extension is first mapped onto the base's scale with base = a + b x extension,
    # fitted on the last `calibration_days` where both exist (an ETF spread is a diluted factor).
    base = build_series(spec["base"], sources).dropna()
    extension = build_series(spec["extension"], sources).dropna()
    later = extension[extension.index > base.index.max()]
    if spec.get("calibrate"):
        overlap = pd.concat([base, extension], axis=1, keys=["base", "extension"], sort=True).dropna()
        overlap = overlap.tail(spec.get("calibration_days", 504))
        slope, intercept = np.polyfit(overlap["extension"], overlap["base"], 1)
        later = intercept + slope * later
    return pd.concat([base, later]).sort_index()


SOURCE_TYPES = {
    "french": french_factor,
    "etf": etf_factor,
    "etf_spread": etf_spread_factor,
    "fx": fx_factor,
    "yield": yield_series,
    "splice": splice_series,
}


# Which spec fields name a price ticker, per source type (french uses none), and which fields
# hold nested specs (splice combines two).
SOURCE_TICKER_FIELDS = {"french": [], "etf": ["ticker"], "etf_spread": ["long", "short"],
                        "fx": ["ticker"], "yield": ["ticker"], "splice": []}
NESTED_SPEC_FIELDS = {"splice": ["base", "extension"]}


def spec_tickers(spec: dict) -> list[str]:
    """Every price ticker a source spec reads, including inside nested specs."""
    tickers = [spec[field] for field in SOURCE_TICKER_FIELDS[spec["source"]]]
    for field in NESTED_SPEC_FIELDS.get(spec["source"], []):
        tickers += spec_tickers(spec[field])
    return tickers


def factor_input_tickers(registry: dict, factor_ids: list[str], mode: str) -> dict[str, list[str]]:
    """{ticker: [factor ids built from it]} for the active factors in this mode."""
    specs, _dropped = resolve_specs(registry, factor_ids, mode)
    tickers: dict[str, list[str]] = {}
    for factor_id, spec in specs.items():
        for ticker in spec_tickers(spec):
            tickers.setdefault(ticker, []).append(factor_id)
    return tickers


def build_series(spec: dict, sources) -> pd.Series:
    builder = SOURCE_TYPES.get(spec["source"])
    if builder is None:
        raise ValueError(f"Unknown source type {spec['source']!r}. Known types: {sorted(SOURCE_TYPES)}")
    return builder(spec, sources)


# ── Which factors, and which spec each one uses in a mode ────────────────────
def preset_controlled_factors(registry: dict) -> set[str]:
    """Factors that model presets switch on/off: every factor named in any preset."""
    return {factor_id for ids in registry["models"].values() for factor_id in ids}


def select_factors(registry: dict, model: str | None = None) -> list[str]:
    """Which factor ids are on (before applying the factor data mode).

    With no model: each factor's own `enabled` flag.
    With a model preset: the preset decides every factor that appears in ANY preset
    (today, the academic ones); all other factors keep their own `enabled` flag.
    """
    factors = registry["factors"]
    if model is None:
        return [factor_id for factor_id, spec in factors.items() if spec.get("enabled")]

    preset_controlled = preset_controlled_factors(registry)
    chosen = set(registry["models"][model])
    selected = []
    for factor_id, spec in factors.items():
        is_on = (factor_id in chosen) if factor_id in preset_controlled else spec.get("enabled")
        if is_on:
            selected.append(factor_id)
    return selected


def resolve_specs(registry: dict, factor_ids: list[str], mode: str,
                  sources=None) -> tuple[dict[str, dict], list[str]]:
    """The source spec each factor uses in `mode`, plus the ids dropped in this mode.

    proxy_key mode (etf):  a factor with that block uses it instead of its main source.
    splice_key mode (hybrid): a factor keeps its main source and is extended by that block after its
        last date, but only if the block tracks it with correlation >= min_proxy_correlation (measured
        on real data, so `sources` is used, or created for this mode).
    A factor that still needs one of the mode's `unavailable_sources` is dropped.
    """
    mode_config = registry["factor_data_modes"][mode]
    proxy_key = mode_config.get("proxy_key")
    splice_key = mode_config.get("splice_key")
    unavailable = set(mode_config.get("unavailable_sources", []))

    specs, dropped = {}, []
    for factor_id in factor_ids:
        spec = registry["factors"][factor_id]
        if proxy_key and proxy_key in spec:
            specs[factor_id] = spec[proxy_key]
        elif splice_key and splice_key in spec:
            if sources is None:
                sources = FactorDataSources(registry=registry, mode=mode)
            if proxy_correlation(spec, spec[splice_key], sources) >= mode_config["min_proxy_correlation"]:
                specs[factor_id] = {"source": "splice", "base": spec, "extension": spec[splice_key],
                                    "calibrate": True, "calibration_days": mode_config.get("calibration_days", 504)}
            else:
                dropped.append(factor_id)
        elif spec["source"] in unavailable:
            dropped.append(factor_id)
        else:
            specs[factor_id] = spec
    return specs, dropped


def proxy_correlation(spec: dict, proxy_spec: dict, sources) -> float:
    """Daily correlation of a factor with its proxy over all dates both exist."""
    both = pd.concat([build_series(spec, sources), build_series(proxy_spec, sources)], axis=1, sort=True).dropna()
    return float(both.iloc[:, 0].corr(both.iloc[:, 1]))


def estimated_after(specs: dict[str, dict], sources) -> dict[str, pd.Timestamp]:
    """For spliced factors: the last date of real (base) data; values after it are estimates."""
    return {factor_id: build_series(spec["base"], sources).dropna().index.max()
            for factor_id, spec in specs.items() if spec["source"] == "splice"}


def build_factor_returns(factor_ids: list[str] | None = None, sources=None) -> pd.DataFrame:
    """Daily factor returns (dates x factor ids) for the sources' mode. Defaults to enabled factors.

    Factors with no data in this mode are left out (see `resolve_specs` for which).
    Dates are the union across factors; a factor is NaN on dates it has no data.
    Regressions later keep only fully overlapping dates.
    """
    sources = sources or FactorDataSources()
    if factor_ids is None:
        factor_ids = select_factors(sources.registry)
    specs, _dropped = resolve_specs(sources.registry, factor_ids, sources.mode, sources)

    columns = {}
    for factor_id, spec in specs.items():
        try:
            columns[factor_id] = build_series(spec, sources)
        except ValueError as error:
            raise ValueError(f"Factor {factor_id}: {error}") from error

    if not columns:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    matrix = pd.concat(columns, axis=1, sort=True)
    matrix.index.name = "date"
    return matrix


# ── Proxy quality: how well does each ETF stand-in track its French factor? ──
def proxy_quality(french_sources, proxy_sources, recent_days: int = TRADING_DAYS_PER_YEAR) -> pd.DataFrame:
    """Compare each factor's ETF proxy with the French factor it replaces, on shared dates.

    corr:       how closely they move together (1.0 = perfect stand-in)
    vol ratio:  proxy volatility / French volatility (<1 = diluted proxy, so its betas run larger)
    """
    registry = french_sources.registry
    proxy_key = registry["factor_data_modes"][proxy_sources.mode].get("proxy_key")
    with_proxy = [factor_id for factor_id, spec in registry["factors"].items() if proxy_key in spec]

    french = build_factor_returns(with_proxy, french_sources)
    proxy = build_factor_returns(with_proxy, proxy_sources)
    rows = {}
    for factor_id in with_proxy:
        both = pd.concat([french[factor_id], proxy[factor_id]], axis=1, keys=["french", "proxy"]).dropna()
        recent = both.tail(recent_days)
        rows[factor_id] = {
            "proxy": describe_spec(registry["factors"][factor_id][proxy_key]),
            "corr_all": round(both["french"].corr(both["proxy"]), 2),
            f"corr_last_{recent_days}d": round(recent["french"].corr(recent["proxy"]), 2),
            "vol_ratio": round(both["proxy"].std() / both["french"].std(), 2),
            "french_vol": f"{both['french'].std() * np.sqrt(TRADING_DAYS_PER_YEAR):.1%}",
            "overlap_days": len(both),
        }
    return pd.DataFrame(rows).T


def describe_spec(spec: dict) -> str:
    """Short human-readable label for a source spec, e.g. 'IWM - IWB'."""
    if spec["source"] == "splice":
        return f"{describe_spec(spec['base'])}, then {describe_spec(spec['extension'])}"
    if spec["source"] == "etf_spread":
        return f"{spec['long']} - {spec['short']}"
    if spec["source"] == "etf":
        return f"{spec['ticker']} - RF"
    return spec.get("ticker") or spec.get("column") or spec["source"]
