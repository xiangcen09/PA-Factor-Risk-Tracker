"""Portfolio weights, per-holding regressions (incl. short history), exposures and attribution."""

import numpy as np
import pandas as pd
import pytest

from src.models.exposures import (attribution, beta_table, compute_weights, currency_exposure,
                                  portfolio_exposures, regress_holdings, synthetic_portfolio_returns)
from src.models.regression import RegressionSpec, run_regression

SPEC = RegressionSpec(window=252, rolling_window=126, newey_west_lags=5, min_observations=126,
                      absolute_min_observations=30, periods_per_year=252)
FACTOR_NAMES = ["MKT", "SMB"]


def make_returns(true_betas: dict, n_days=400, seed=0):
    """Factor returns plus one excess-return column per holding, with known betas."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    factors = pd.DataFrame(rng.normal(0, 0.01, (n_days, 2)), index=dates, columns=FACTOR_NAMES)
    holdings = pd.DataFrame({
        name: factors @ pd.Series(betas, index=FACTOR_NAMES) + rng.normal(0, 0.002, n_days)
        for name, betas in true_betas.items()
    })
    return holdings, factors


# ── Weights ──────────────────────────────────────────────────────────────────
def test_weights_are_share_of_net_liquidation_value_in_cad():
    positions = pd.DataFrame({
        "symbol":   ["AAPL", "RY", "SHRT", "CASH"],
        "currency": ["USD", "CAD", "USD", "CAD"],
        "quantity": [10, 100, -5, 1400],
        "is_cash":  [False, False, False, True],
        "ticker":   ["AAPL", "RY.TO", "SHRT", None],
    })
    prices = {"AAPL": 100.0, "RY.TO": 14.0, "SHRT": 40.0}
    units_per_usd = {"USD": 1.0, "CAD": 1.4}
    weights = compute_weights(positions, prices, units_per_usd, base_currency="CAD")
    # Values in CAD: AAPL 1400, RY 1400, short -280, cash 1400 -> NLV 3920.
    assert weights.loc["AAPL", "market_value"] == pytest.approx(1400)
    assert weights.loc["SHRT", "weight"] == pytest.approx(-280 / 3920)  # shorts are negative
    assert weights.loc["CASH_CAD", "weight"] == pytest.approx(1400 / 3920)
    assert weights["weight"].sum() == pytest.approx(1.0)

    # USD exposure for a CAD investor: the long and the short both count (net 1120 of 3920).
    by_currency = currency_exposure(weights)
    assert by_currency["USD"] == pytest.approx((1400 - 280) / 3920)
    assert by_currency["CAD"] == pytest.approx(2800 / 3920)


# ── Exposures ────────────────────────────────────────────────────────────────
def test_portfolio_beta_equals_weighted_sum_of_holding_betas():
    returns, factors = make_returns({"A": [1.2, 0.5], "B": [0.8, -0.3]})
    weights = pd.Series({"A": 0.6, "B": 0.3, "CASH_CAD": 0.1})

    holding_betas = beta_table(regress_holdings(returns, factors, SPEC))
    exposures = portfolio_exposures(weights, holding_betas)

    # Regress the synthetic portfolio directly: by linearity of OLS the betas must match.
    portfolio = run_regression(synthetic_portfolio_returns(weights, returns), factors.tail(252), SPEC)
    pd.testing.assert_series_equal(exposures, portfolio.betas, atol=1e-10, check_names=False)


def test_cash_and_unregressed_holdings_contribute_zero():
    betas = pd.DataFrame({"MKT": [1.0]}, index=["A"])
    weights = pd.Series({"A": 0.5, "CASH_CAD": 0.3, "UNKNOWN": 0.2})
    assert portfolio_exposures(weights, betas)["MKT"] == pytest.approx(0.5)


def test_attribution_adds_up_to_portfolio_exposure():
    betas = pd.DataFrame({"MKT": [1.2, 0.8], "SMB": [0.5, -0.3]}, index=["A", "B"])
    weights = pd.Series({"A": 0.6, "B": 0.4})
    table = attribution(weights, betas)
    assert table.loc["A", "MKT"] == pytest.approx(0.72)
    pd.testing.assert_series_equal(table.sum(), portfolio_exposures(weights, betas), check_names=False)


# ── Window and short history ─────────────────────────────────────────────────
def test_regression_uses_trailing_window():
    returns, factors = make_returns({"A": [1.0, 0.0]})
    result = regress_holdings(returns, factors, SPEC)["A"].result
    assert result.n_obs == 252
    assert result.end == factors.index[-1]


def test_full_history_holding_is_ok():
    returns, factors = make_returns({"A": [1.0, 0.0]})
    assert regress_holdings(returns, factors, SPEC)["A"].status == "ok"


def test_short_history_is_regressed_and_flagged():
    returns, factors = make_returns({"NEWCO": [1.5, 0.0]})
    returns.iloc[:-80] = np.nan  # listed 80 days ago
    regression = regress_holdings(returns, factors, SPEC)["NEWCO"]
    assert regression.status == "short_history"
    assert regression.result.n_obs == 80
    assert regression.result.betas["MKT"] == pytest.approx(1.5, abs=0.1)


def test_short_history_uses_proxy_when_assigned():
    returns, factors = make_returns({"NEWCO": [1.5, 0.0], "XLK": [1.1, -0.2]})
    returns.loc[returns.index[:-80], "NEWCO"] = np.nan  # listed 80 days ago
    regression = regress_holdings(returns, factors, SPEC, proxies={"NEWCO": "XLK"})["NEWCO"]
    assert regression.status == "proxy"
    assert regression.used == "XLK"
    assert regression.result.betas["MKT"] == pytest.approx(1.1, abs=0.05)
    assert "80" in regression.note  # the note says how much own history there was


def test_proxy_is_ignored_when_history_is_long_enough():
    returns, factors = make_returns({"A": [1.0, 0.0], "XLK": [1.1, -0.2]})
    regression = regress_holdings(returns, factors, SPEC, proxies={"A": "XLK"})["A"]
    assert regression.status == "ok"
    assert regression.used == "A"


def test_too_little_data_is_not_regressed_but_listed():
    returns, factors = make_returns({"TINY": [1.0, 0.0]})
    returns.iloc[:-10] = np.nan
    regressions = regress_holdings(returns, factors, SPEC)
    assert regressions["TINY"].status == "not_regressed"
    assert regressions["TINY"].result is None
    assert "TINY" not in beta_table(regressions).index
