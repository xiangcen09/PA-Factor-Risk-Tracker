"""Orthogonalization, the Frisch-Waugh guarantee, ridge, and collinearity diagnostics."""

import numpy as np
import pandas as pd
import pytest

from src.models.collinearity import diagnose
from src.models.orthogonalize import orthogonalization_targets, residualize
from src.models.regression import RegressionSpec, rolling_betas, run_regression

SPEC = RegressionSpec(window=252, rolling_window=126, newey_west_lags=5, min_observations=126,
                      absolute_min_observations=30, periods_per_year=252)

TOY_REGISTRY = {
    "groups": {
        "academic": {"orthogonalize": False},
        "industry": {"orthogonalize": True, "orthogonalize_against": "enabled_academic"},
        "fx": {"orthogonalize": False},
    },
    "factors": {
        "MKT": {"group": "academic"}, "SMB": {"group": "academic"},
        "TECH": {"group": "industry"}, "ENERGY": {"group": "industry"},
        "USDCAD": {"group": "fx"},
    },
}


def make_data(n=500, seed=0):
    """Academic factors, two sectors that mostly ARE the market, and an asset with known betas."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    mkt, smb = rng.normal(0, 0.01, n), rng.normal(0, 0.005, n)
    tech = 1.2 * mkt - 0.3 * smb + rng.normal(0, 0.006, n)     # correlated ~0.9 with MKT
    energy = 0.8 * mkt + 0.2 * smb + rng.normal(0, 0.01, n)
    factors = pd.DataFrame({"MKT": mkt, "SMB": smb, "TECH": tech, "ENERGY": energy}, index=dates)
    asset = pd.Series(0.0001 + 1.0 * mkt + 0.4 * smb + 0.7 * tech + rng.normal(0, 0.004, n), index=dates)
    return asset, factors


TARGETS = {"TECH": ["MKT", "SMB"], "ENERGY": ["MKT", "SMB"]}


# ── Which factors get orthogonalized, against what ───────────────────────────
def test_targets_come_from_the_yaml_groups():
    targets = orthogonalization_targets(TOY_REGISTRY, ["MKT", "SMB", "TECH", "USDCAD"])
    assert targets == {"TECH": ["MKT", "SMB"]}  # fx group isn't orthogonalized


def test_targets_use_only_the_active_academic_factors():
    assert orthogonalization_targets(TOY_REGISTRY, ["MKT", "TECH"]) == {"TECH": ["MKT"]}


def test_bad_orthogonalize_against_is_a_clear_error():
    registry = {**TOY_REGISTRY, "groups": {**TOY_REGISTRY["groups"],
                                           "industry": {"orthogonalize": True, "orthogonalize_against": "academic"}}}
    with pytest.raises(ValueError, match="enabled_"):
        orthogonalization_targets(registry, ["MKT", "TECH"])


# ── Residuals ────────────────────────────────────────────────────────────────
def test_residuals_are_uncorrelated_with_academic_factors_and_mean_zero():
    _asset, factors = make_data()
    residual = residualize(factors, TARGETS)
    for sector in ["TECH", "ENERGY"]:
        for academic in ["MKT", "SMB"]:
            assert abs(np.corrcoef(residual[sector], residual[academic])[0, 1]) < 1e-10
        assert abs(residual[sector].mean()) < 1e-15
    pd.testing.assert_frame_equal(residual[["MKT", "SMB"]], factors[["MKT", "SMB"]])  # untouched


def test_residualize_refuses_gaps():
    _asset, factors = make_data()
    factors.iloc[3, 2] = np.nan
    with pytest.raises(ValueError, match="complete rows"):
        residualize(factors, TARGETS)


# ── The guarantee: toggling sectors leaves academic betas unchanged ──────────
def test_adding_orthogonalized_sectors_leaves_academic_betas_and_alpha_unchanged():
    asset, factors = make_data()
    without = run_regression(asset, factors[["MKT", "SMB"]], SPEC)
    with_sectors = run_regression(asset, residualize(factors, TARGETS), SPEC)
    pd.testing.assert_series_equal(with_sectors.betas[["MKT", "SMB"]], without.betas, atol=1e-10)
    assert with_sectors.alpha == pytest.approx(without.alpha, abs=1e-10)
    assert with_sectors.r_squared > without.r_squared  # sectors still add explanatory power


def test_raw_sectors_would_change_academic_betas():
    # Why we orthogonalize: raw TECH steals most of the market beta.
    asset, factors = make_data()
    without = run_regression(asset, factors[["MKT", "SMB"]], SPEC)
    raw = run_regression(asset, factors, SPEC)
    assert abs(raw.betas["MKT"] - without.betas["MKT"]) > 0.5


def test_fast_rolling_matches_a_full_regression_on_the_last_window():
    asset, factors = make_data(n=300)
    rolling = rolling_betas(asset, factors, window=126, orthogonalize=TARGETS)
    last = run_regression(asset.tail(126), residualize(factors.tail(126), TARGETS), SPEC)
    pd.testing.assert_series_equal(rolling.iloc[-1], last.betas, atol=1e-10, check_names=False)


def test_fast_rolling_ridge_matches_full_ridge_on_the_last_window():
    asset, factors = make_data(n=300)
    rolling = rolling_betas(asset, factors, window=126, orthogonalize=TARGETS,
                            ridge_penalty=0.1, penalized=["TECH", "ENERGY"])
    last = run_regression(asset.tail(126), residualize(factors.tail(126), TARGETS), SPEC,
                          ridge_penalty=0.1, penalized=["TECH", "ENERGY"])
    pd.testing.assert_series_equal(rolling.iloc[-1], last.betas, atol=1e-10, check_names=False)


def test_rolling_academic_betas_unchanged_when_orthogonalized_in_each_window():
    asset, factors = make_data(n=300)
    without = rolling_betas(asset, factors[["MKT", "SMB"]], window=126)
    with_sectors = rolling_betas(asset, factors, window=126,
                                 orthogonalize=TARGETS)
    pd.testing.assert_frame_equal(with_sectors[["MKT", "SMB"]].dropna(), without.dropna(), atol=1e-8)


# ── Ridge ────────────────────────────────────────────────────────────────────
def test_ridge_with_zero_penalty_equals_ols():
    asset, factors = make_data()
    factors = residualize(factors, TARGETS)
    ols = run_regression(asset, factors, SPEC)
    ridge = run_regression(asset, factors, SPEC, ridge_penalty=0.0, penalized=["TECH", "ENERGY"])
    pd.testing.assert_series_equal(ridge.betas, ols.betas)


def test_ridge_on_sectors_leaves_academic_betas_unchanged():
    asset, factors = make_data()
    factors = residualize(factors, TARGETS)
    ols = run_regression(asset, factors, SPEC)
    ridge = run_regression(asset, factors, SPEC, ridge_penalty=0.1, penalized=["TECH", "ENERGY"])
    pd.testing.assert_series_equal(ridge.betas[["MKT", "SMB"]], ols.betas[["MKT", "SMB"]], atol=1e-10)
    assert ridge.method == "ridge"
    assert np.isnan(ridge.t_stats["TECH"])          # no t-stat for a penalized beta
    assert not np.isnan(ridge.t_stats["MKT"])


def test_ridge_shrinks_an_isolated_factor_by_one_over_one_plus_penalty():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2024-01-01", periods=1000)
    factors = pd.DataFrame({"X": rng.normal(0, 0.01, 1000)}, index=dates)
    factors["X"] -= factors["X"].mean()  # mean zero, so it doesn't overlap the constant
    asset = 0.5 * factors["X"] + rng.normal(0, 0.001, 1000)
    ols = run_regression(asset, factors, SPEC).betas["X"]
    ridge = run_regression(asset, factors, SPEC, ridge_penalty=0.1, penalized=["X"]).betas["X"]
    assert ridge == pytest.approx(ols / 1.1, rel=1e-6)


# ── Collinearity diagnostics ─────────────────────────────────────────────────
def test_unrelated_factors_have_vif_near_one():
    rng = np.random.default_rng(4)
    factors = pd.DataFrame(rng.normal(0, 0.01, (1000, 3)), columns=["A", "B", "C"])
    report = diagnose(factors, max_vif=10, max_condition_number=30)
    assert report.vifs.max() < 1.1
    assert not report.is_high


def test_near_duplicate_factor_is_flagged():
    rng = np.random.default_rng(5)
    factors = pd.DataFrame(rng.normal(0, 0.01, (1000, 2)), columns=["A", "B"])
    factors["A_COPY"] = factors["A"] + rng.normal(0, 0.0005, 1000)
    report = diagnose(factors, max_vif=10, max_condition_number=30)
    assert report.is_high
    assert set(report.high_vifs.index) == {"A", "A_COPY"}
