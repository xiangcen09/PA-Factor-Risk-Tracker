"""Regression engine on synthetic data where the true betas are known."""

import numpy as np
import pandas as pd
import pytest

from src.models.regression import (RegressionSpec, results_table, rolling_betas, run_regression,
                                   significance_stars)

DAILY = RegressionSpec(window=252, rolling_window=126, newey_west_lags=5, min_observations=126,
                       absolute_min_observations=30, periods_per_year=252)
TRUE_BETAS = pd.Series({"MKT": 1.2, "SMB": -0.5, "HML": 0.3})
TRUE_DAILY_ALPHA = 0.0002  # = 5.04% a year


def make_data(n_days=2000, noise=0.001, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    factors = pd.DataFrame(rng.normal(0, 0.01, (n_days, 3)), index=dates, columns=TRUE_BETAS.index)
    asset = TRUE_DAILY_ALPHA + factors @ TRUE_BETAS + rng.normal(0, noise, n_days)
    return asset, factors


def test_recovers_true_betas():
    asset, factors = make_data()
    result = run_regression(asset, factors, DAILY)
    pd.testing.assert_series_equal(result.betas, TRUE_BETAS, atol=0.01, check_names=False)
    assert result.r_squared > 0.98


def test_alpha_is_annualized():
    asset, factors = make_data()
    result = run_regression(asset, factors, DAILY)
    assert result.alpha == pytest.approx(TRUE_DAILY_ALPHA * 252, abs=0.01)


def test_reports_observations_and_dates():
    asset, factors = make_data(n_days=300)
    asset.iloc[:10] = np.nan  # missing asset data is dropped, not filled
    result = run_regression(asset, factors, DAILY)
    assert result.n_obs == 290
    assert result.start == factors.index[10]
    assert result.end == factors.index[-1]


def test_large_true_beta_is_significant_and_zero_beta_is_not():
    rng = np.random.default_rng(1)
    asset, factors = make_data(noise=0.01)
    factors["JUNK"] = rng.normal(0, 0.01, len(factors))  # true beta 0
    result = run_regression(asset, factors, DAILY)
    assert abs(result.t_stats["MKT"]) > 10
    assert abs(result.t_stats["JUNK"]) < 3


@pytest.mark.parametrize("t, stars", [(1.95, ""), (1.96, "*"), (-2.0, "*"), (2.57, "*"),
                                      (2.58, "**"), (-5.0, "**"), (float("nan"), "")])
def test_significance_stars(t, stars):
    assert significance_stars(t) == stars


def test_results_table_has_one_row_per_name():
    asset, factors = make_data(n_days=300)
    table = results_table({"A": run_regression(asset, factors, DAILY),
                           "B": run_regression(asset * 2, factors, DAILY)})
    assert list(table.index) == ["A", "B"]
    assert {"alpha", "r_squared", "n_obs", "MKT", "MKT_t", "MKT_stars"} <= set(table.columns)
    assert table.loc["B", "MKT"] == pytest.approx(2 * table.loc["A", "MKT"])


def test_rolling_betas_track_a_beta_change():
    # The asset's market beta jumps from 1 to 2 halfway through.
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2020-01-01", periods=600)
    factors = pd.DataFrame({"MKT": rng.normal(0, 0.01, 600)}, index=dates)
    beta = np.where(np.arange(600) < 300, 1.0, 2.0)
    asset = pd.Series(beta * factors["MKT"] + rng.normal(0, 0.001, 600), index=dates)

    rolling = rolling_betas(asset, factors, window=126)
    assert rolling["MKT"].first_valid_index() == dates[125]  # first full window
    assert rolling["MKT"].iloc[250] == pytest.approx(1.0, abs=0.05)
    assert rolling["MKT"].iloc[-1] == pytest.approx(2.0, abs=0.05)
