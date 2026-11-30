"""Variance decomposition, risk contributions, effective bets, FX split, raw-beta conversion."""

import numpy as np
import pandas as pd
import pytest

from src.models.orthogonalize import residualization_coefficients, residualize, to_raw_betas
from src.models.regression import RegressionSpec, run_regression
from src.models.risk import (effective_bets_by_risk, effective_bets_by_weight, fx_decomposition,
                             risk_contributions, variance_decomposition)

SPEC = RegressionSpec(window=252, rolling_window=126, newey_west_lags=5, min_observations=126,
                      absolute_min_observations=30, periods_per_year=252)


def portfolio_and_factors(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n)
    mkt = rng.normal(0, 0.01, n)
    factors = pd.DataFrame({"MKT": mkt, "SMB": rng.normal(0, 0.005, n),
                            "HEDGE": -0.5 * mkt + rng.normal(0, 0.004, n)}, index=dates)
    portfolio = pd.Series(0.8 * factors["MKT"] + 0.3 * factors["SMB"] + 0.6 * factors["HEDGE"]
                          + rng.normal(0, 0.004, n), index=dates)
    return portfolio, factors


# ── Variance decomposition ───────────────────────────────────────────────────
def test_factor_plus_specific_equals_total_and_contributions_add_up():
    portfolio, factors = portfolio_and_factors()
    betas = run_regression(portfolio, factors, SPEC).betas
    split = variance_decomposition(portfolio, factors, betas, 252)
    assert split.factor_variance + split.specific_variance == pytest.approx(split.total_variance)
    assert split.contributions.sum() == pytest.approx(split.factor_share)
    # With OLS betas, specific variance is exactly the residual variance.
    residual = portfolio - run_regression(portfolio, factors, SPEC).alpha / 252 - factors @ betas
    assert split.specific_variance == pytest.approx(residual.var(), rel=1e-6)


def test_hedging_factor_has_negative_contribution():
    portfolio, factors = portfolio_and_factors()
    betas = run_regression(portfolio, factors, SPEC).betas
    split = variance_decomposition(portfolio, factors, betas, 252)
    assert split.contributions["HEDGE"] < 0 < split.contributions["MKT"]


def test_annualized_vol():
    portfolio, factors = portfolio_and_factors()
    split = variance_decomposition(portfolio, factors, run_regression(portfolio, factors, SPEC).betas, 252)
    assert split.total_vol == pytest.approx(portfolio.std() * np.sqrt(252))


def test_holding_risk_contributions_sum_to_one_and_favor_volatile_names():
    rng = np.random.default_rng(1)
    returns = pd.DataFrame({"CALM": rng.normal(0, 0.005, 800), "WILD": rng.normal(0, 0.03, 800)})
    contributions = risk_contributions(returns, pd.Series({"CALM": 0.5, "WILD": 0.5}))
    assert contributions.sum() == pytest.approx(1.0)
    assert contributions["WILD"] > 0.9  # same weight, ~36x the variance


# ── Effective number of bets ─────────────────────────────────────────────────
def test_effective_bets_by_weight():
    assert effective_bets_by_weight(pd.Series([0.1] * 10)) == pytest.approx(10)
    assert effective_bets_by_weight(pd.Series([0.9, 0.1])) == pytest.approx(1 / (0.81 + 0.01))


def test_effective_bets_by_risk_equal_uncorrelated_is_n():
    covariance = pd.DataFrame(np.eye(5) * 0.0004, index=list("ABCDE"), columns=list("ABCDE"))
    assert effective_bets_by_risk(covariance, pd.Series(0.2, index=list("ABCDE"))) == pytest.approx(5)


def test_effective_bets_by_risk_identical_positions_is_one():
    covariance = pd.DataFrame(np.full((4, 4), 0.0004), index=list("ABCD"), columns=list("ABCD"))
    assert effective_bets_by_risk(covariance, pd.Series(0.25, index=list("ABCD"))) == pytest.approx(1)


# ── FX split ─────────────────────────────────────────────────────────────────
def test_fx_decomposition_contributions_sum_to_one_and_hedge_shows():
    rng = np.random.default_rng(2)
    n = 1000
    asset = pd.Series(rng.normal(0, 0.01, n))
    fx = pd.Series(-0.3 * asset + rng.normal(0, 0.003, n)) * 0.6  # 60% foreign; USD rises when stocks fall
    base = (1 + asset) * (1 + fx) - 1  # simplification of the per-holding formula, enough for the identity
    split = fx_decomposition(asset, fx, base, 252)
    assert split.contributions.sum() == pytest.approx(1.0)
    assert split.contributions["fx"] < 0              # currency moves offset asset moves
    assert split.base_vol < split.fx_neutral_vol      # so unhedged is less volatile


# ── Raw betas: today's exposures applied to historical factor moves ──────────
def test_raw_betas_reproduce_the_fitted_return_up_to_a_constant():
    rng = np.random.default_rng(3)
    n = 400
    factors = pd.DataFrame({"MKT": rng.normal(0, 0.01, n), "SMB": rng.normal(0, 0.005, n)})
    factors["TECH"] = 1.2 * factors["MKT"] + rng.normal(0, 0.006, n)
    targets = {"TECH": ["MKT", "SMB"]}
    betas = pd.Series({"MKT": 1.0, "SMB": 0.3, "TECH": 0.7})

    fitted_on_residuals = residualize(factors, targets) @ betas
    raw = to_raw_betas(betas, residualization_coefficients(factors, targets))
    fitted_on_raw = factors @ raw
    difference = fitted_on_residuals - fitted_on_raw
    assert difference.std() < 1e-12            # same exposure, only a constant apart
    assert raw["TECH"] == betas["TECH"]
    assert raw["MKT"] < betas["MKT"]           # market beta absorbs -0.7 x 1.2
