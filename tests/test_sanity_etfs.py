"""Sanity checks against well-known ETFs on recent real data (CLAUDE.md "Testing").

These need downloaded data (cached after the first run), so they are `network` tests:
    uv run pytest -m network
"""

import pandas as pd
import pytest

from src.config import load_factor_registry
from src.data.factors import select_factors
from src.models.analysis import regress_tickers

pytestmark = pytest.mark.network

TICKERS = ["SPY", "IWM", "IWD", "IWF", "MTUM", "XLU"]


@pytest.fixture(scope="module")
def ff7():
    """FF5 + Momentum + Short-Term Reversal on Ken French data, trailing 252 days."""
    return regress_tickers(TICKERS, model="FF7", mode="french")


@pytest.fixture(scope="module")
def etf_mode():
    return regress_tickers(TICKERS, model="FF7", mode="etf")


# ── Ken French FF7 (the CLAUDE.md checks) ───────────────────────────────────
def test_spy_market_beta_near_one_and_high_r_squared(ff7):
    assert 0.95 <= ff7["SPY"].betas["MKT"] <= 1.05
    assert ff7["SPY"].r_squared > 0.95


def test_iwm_has_clearly_positive_size_beta(ff7):
    assert ff7["IWM"].betas["SMB"] > 0.3
    assert ff7["IWM"].t_stats["SMB"] > 2.58


def test_value_etf_has_more_value_than_growth_etf(ff7):
    assert ff7["IWD"].betas["HML"] > ff7["IWF"].betas["HML"]


def test_mtum_has_positive_momentum_beta(ff7):
    assert ff7["MTUM"].betas["MOM"] > 0


def test_utilities_have_market_beta_below_one(ff7):
    assert ff7["XLU"].betas["MKT"] < 1


def test_window_is_trailing_252_days(ff7):
    assert ff7["SPY"].n_obs == 252


# ── ETF proxy mode ───────────────────────────────────────────────────────────
def test_etf_mode_drops_factors_without_a_proxy(etf_mode):
    assert "CMA" not in etf_mode["SPY"].betas.index
    assert "STREV" not in etf_mode["SPY"].betas.index


def test_etf_mode_spy_market_beta_near_one(etf_mode):
    assert 0.95 <= etf_mode["SPY"].betas["MKT"] <= 1.05
    assert etf_mode["SPY"].r_squared > 0.95


def test_etf_mode_iwm_size_beta_positive(etf_mode):
    assert etf_mode["IWM"].betas["SMB"] > 0


def test_etf_mode_is_more_recent(ff7, etf_mode):
    assert etf_mode["SPY"].end > ff7["SPY"].end


# ── Orthogonalization: toggling industry factors leaves academic betas unchanged ──
def factor_lists():
    """FF7 with every enabled orthogonalized factor (sectors), and FF7 with none of them."""
    registry = load_factor_registry()
    with_sectors = select_factors(registry, "FF7")
    academic_only = [factor_id for factor_id in with_sectors
                     if not registry["groups"][registry["factors"][factor_id]["group"]].get("orthogonalize")]
    assert len(with_sectors) > len(academic_only)  # sectors really are on in the YAML
    return with_sectors, academic_only


@pytest.mark.parametrize("mode", ["french", "etf"])
@pytest.mark.parametrize("ridge", [False, True])
def test_toggling_industry_factors_leaves_academic_betas_unchanged(mode, ridge):
    # US listings, so every name trades on exactly the window's dates.
    with_sectors, academic_only = factor_lists()
    tickers = ["XOM", "AAPL", "JPM", "SPY"]
    on = regress_tickers(tickers, model="FF7", mode=mode, factor_ids=with_sectors, ridge=ridge)
    off = regress_tickers(tickers, model="FF7", mode=mode, factor_ids=academic_only, ridge=ridge)
    for ticker in tickers:
        academic = off[ticker].betas.index
        pd.testing.assert_series_equal(on[ticker].betas[academic], off[ticker].betas, atol=1e-8)
        assert on[ticker].alpha == pytest.approx(off[ticker].alpha, abs=1e-8)


@pytest.mark.parametrize("mode", ["french", "etf"])
def test_extra_registry_factors_work_end_to_end(mode):
    # Off by default in factors.yaml; each should clearly explain an obvious ticker when switched on.
    registry = load_factor_registry()
    extras = [f for f, spec in registry["factors"].items() if not spec.get("enabled")]
    checks = {"SEMIS": ("SOXX", +1), "DEFENSE": ("LMT", +1), "DURATION": ("IEF", +1),
              "CREDIT": ("JNK", +1), "USDCAD": ("FXC", -1)}
    assert set(checks) == set(extras), "update this test when the registry's extra factors change"
    ids = select_factors(registry, "FF7") + extras
    results = regress_tickers([ticker for ticker, _ in checks.values()], model="FF7", mode=mode, factor_ids=ids)
    for factor, (ticker, sign) in checks.items():
        assert sign * results[ticker].t_stats[factor] > 2.58, f"{ticker} on {factor}"


def test_energy_stock_loads_on_energy_sector(ff7):
    with_sectors, _ = factor_lists()
    xom = regress_tickers(["XOM"], model="FF7", factor_ids=with_sectors)["XOM"]
    assert xom.betas["XLE"] > 0.5 and xom.t_stats["XLE"] > 2.58
