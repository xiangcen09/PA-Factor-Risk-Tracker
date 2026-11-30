"""Tests for building the factor matrix from the registry, on small hand-made data."""

import pandas as pd
import pytest

from src.config import load_factor_registry
from src.data.factors import (SOURCE_TYPES, FactorDataSources, build_factor_returns,
                              proxy_quality, resolve_specs, select_factors)

DATES = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])

# A toy registry with every source type and both data modes. Nothing here exists in Python
# code: if this works, adding these factors to the real YAML needs no code change.
TOY_REGISTRY = {
    "factor_data_modes": {
        "french": {"risk_free": {"source": "french", "dataset": "ff", "column": "RF"}},
        "etf": {"risk_free": {"source": "yield", "ticker": "^IRX"},
                "proxy_key": "etf_proxy", "unavailable_sources": ["french"]},
    },
    "default_factor_data": "french",
    "factors": {
        "MKT":    {"source": "french", "dataset": "ff", "column": "Mkt-RF", "enabled": True,
                   "etf_proxy": {"source": "etf", "ticker": "VTI"}},
        "SMB":    {"source": "french", "dataset": "ff", "column": "SMB", "enabled": True},  # no proxy
        "TECH":   {"source": "etf", "ticker": "XLK", "enabled": True},
        "SPREAD": {"source": "etf_spread", "long": "AAA", "short": "BBB", "enabled": False},
        "FX":     {"source": "fx", "ticker": "CAD=X", "enabled": False},
    },
    "models": {"CAPM": ["MKT"], "FF2": ["MKT", "SMB"]},
}

PRICE_PATHS = {
    "XLK": [100.0, 110.0, 99.0], "VTI": [200.0, 202.0, 200.0],
    "AAA": [50.0, 55.0, 55.0], "BBB": [20.0, 21.0, 21.0],
    "CAD=X": [1.25, 1.375, 1.375], "^IRX": [5.04, 5.04, 5.04],
}


class FakeSources(FactorDataSources):
    """The real data-source logic (modes, risk-free) with known numbers instead of downloads."""

    def __init__(self, mode="french"):
        super().__init__(registry=TOY_REGISTRY, mode=mode)

    def french(self, dataset_key):
        return pd.DataFrame({"Mkt-RF": [0.01, -0.02, 0.005], "SMB": [0.0, 0.001, 0.002],
                             "RF": [0.0001, 0.0001, 0.0001]}, index=DATES)

    def closes(self, ticker):
        return pd.Series(PRICE_PATHS[ticker], index=DATES)


def build(factor_ids, mode="french"):
    return build_factor_returns(factor_ids, sources=FakeSources(mode))


# ── Source types ─────────────────────────────────────────────────────────────
def test_french_factor_is_taken_as_is():
    assert list(build(["MKT"])["MKT"]) == [0.01, -0.02, 0.005]


def test_etf_factor_is_excess_return():
    tech = build(["TECH"])["TECH"].dropna()
    assert tech.iloc[0] == pytest.approx(0.10 - 0.0001)   # 100 -> 110
    assert tech.iloc[1] == pytest.approx(-0.10 - 0.0001)  # 110 -> 99


def test_etf_spread_is_long_minus_short():
    spread = build(["SPREAD"])["SPREAD"].dropna()
    assert spread.iloc[0] == pytest.approx(0.10 - 0.05)
    assert spread.iloc[1] == pytest.approx(0.0)


def test_fx_factor_is_percent_change():
    assert build(["FX"])["FX"].dropna().iloc[0] == pytest.approx(0.10)


def test_yield_becomes_daily_rate_known_one_day_ahead():
    risk_free = FakeSources(mode="etf").risk_free()
    assert risk_free.index[0] == DATES[1]  # rate quoted on day 1 is earned on day 2
    assert risk_free.iloc[0] == pytest.approx(1.0504 ** (1 / 252) - 1)  # about 0.0195%/day


def test_unknown_source_type_is_a_clear_error():
    registry = {**TOY_REGISTRY, "factors": {"BAD": {"source": "crystal_ball"}}}
    sources = FakeSources()
    sources.registry = registry
    with pytest.raises(ValueError, match="BAD.*crystal_ball"):
        build_factor_returns(["BAD"], sources=sources)


def test_columns_follow_requested_ids():
    assert list(build(["TECH", "MKT"]).columns) == ["TECH", "MKT"]


# ── Selection and factor data modes ──────────────────────────────────────────
def test_default_uses_enabled_flags():
    assert select_factors(TOY_REGISTRY) == ["MKT", "SMB", "TECH"]


def test_model_preset_controls_only_preset_factors():
    # CAPM turns SMB off; TECH isn't in any preset, so it keeps its own enabled flag.
    assert select_factors(TOY_REGISTRY, model="CAPM") == ["MKT", "TECH"]


def test_etf_mode_swaps_in_proxy_and_drops_factors_without_one():
    specs, dropped = resolve_specs(TOY_REGISTRY, ["MKT", "SMB", "TECH"], "etf")
    assert specs["MKT"] == {"source": "etf", "ticker": "VTI"}
    assert specs["TECH"]["ticker"] == "XLK"  # non-French factor: unchanged
    assert dropped == ["SMB"]


def test_etf_mode_uses_its_own_risk_free_rate():
    daily_rf = 1.0504 ** (1 / 252) - 1
    matrix = build(["MKT", "SMB", "TECH"], mode="etf")
    assert list(matrix.columns) == ["MKT", "TECH"]
    assert matrix["MKT"].dropna().iloc[0] == pytest.approx(0.01 - daily_rf)  # VTI 200 -> 202
    assert matrix["TECH"].dropna().iloc[0] == pytest.approx(0.10 - daily_rf)


def test_unknown_mode_is_a_clear_error():
    with pytest.raises(ValueError, match="crystal_ball"):
        FakeSources(mode="crystal_ball")


def test_proxy_quality_compares_proxy_with_french():
    table = proxy_quality(FakeSources("french"), FakeSources("etf"))
    assert list(table.index) == ["MKT"]  # the only toy factor with a proxy
    assert table.loc["MKT", "proxy"] == "VTI - RF"
    assert table.loc["MKT", "overlap_days"] == 2


# ── The real registry ────────────────────────────────────────────────────────
def test_every_spec_in_real_registry_has_a_known_source_type():
    registry = load_factor_registry()
    for factor_id, spec in registry["factors"].items():
        assert spec["source"] in SOURCE_TYPES, f"{factor_id} uses unknown source {spec['source']}"
        for mode in registry["factor_data_modes"].values():
            proxy = spec.get(mode.get("proxy_key", ""))
            if proxy:
                assert proxy["source"] in SOURCE_TYPES, f"{factor_id} proxy: {proxy['source']}"
    for mode_name, mode in registry["factor_data_modes"].items():
        assert mode["risk_free"]["source"] in SOURCE_TYPES, f"{mode_name} risk-free source"


def test_real_registry_etf_mode_drops_cma_and_strev_from_ff7():
    registry = load_factor_registry()
    _specs, dropped = resolve_specs(registry, registry["models"]["FF7"], "etf")
    assert dropped == ["CMA", "STREV"]


@pytest.mark.network
def test_real_factor_matrix_builds_in_both_modes():
    french = build_factor_returns(sources=FactorDataSources(mode="french")).dropna()
    etf = build_factor_returns(sources=FactorDataSources(mode="etf")).dropna()
    for matrix in (french, etf):
        assert len(matrix) > 1000
        assert matrix.abs().max().max() < 0.5  # daily returns, decimals
    assert etf.index.max() > french.index.max()  # the point of ETF mode: more recent data
