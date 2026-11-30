"""Correlation clustering and concentration flags on synthetic data with planted groups."""

import numpy as np
import pandas as pd
import pytest

from src.data.factors import SOURCE_TICKER_FIELDS, SOURCE_TYPES, factor_input_tickers
from src.models.risk import (cluster_order, correlated_clusters, correlation_matrix, opposite_pairs,
                             rolling_correlation)


def planted_returns(n=500, seed=0):
    """Group A (3 names, corr ~0.9), group B (2 names, corr ~0.8), and one unrelated name C."""
    rng = np.random.default_rng(seed)
    common_a, common_b = rng.normal(0, 0.01, n), rng.normal(0, 0.01, n)
    names = {
        "A1": common_a + rng.normal(0, 0.0033, n), "B1": common_b + rng.normal(0, 0.005, n),
        "A2": common_a + rng.normal(0, 0.0033, n), "C": rng.normal(0, 0.01, n),
        "A3": common_a + rng.normal(0, 0.0033, n), "B2": common_b + rng.normal(0, 0.005, n),
    }
    return pd.DataFrame(names, index=pd.bdate_range("2024-01-01", periods=n))


WEIGHTS = pd.Series({"A1": 0.10, "A2": 0.15, "A3": 0.05, "B1": 0.20, "B2": 0.10, "C": 0.40})


def test_planted_groups_are_found_and_loner_is_not():
    corr = correlation_matrix(planted_returns(), min_periods=30)
    clusters = correlated_clusters(corr, WEIGHTS, threshold=0.7)
    assert sorted(sorted(c.members) for c in clusters) == [["A1", "A2", "A3"], ["B1", "B2"]]  # C is alone


def test_cluster_stats_and_order_by_weight():
    corr = correlation_matrix(planted_returns(), min_periods=30)
    weights = WEIGHTS.copy()
    weights["B1"] = 0.30  # make group B the heavier one: it should come first
    clusters = correlated_clusters(corr, weights, threshold=0.7)
    assert sorted(clusters[0].members) == ["B1", "B2"]
    assert clusters[0].combined_weight == pytest.approx(0.40)
    for cluster in clusters:
        assert cluster.average_correlation >= 0.7
        assert cluster.min_correlation <= cluster.average_correlation


def test_high_threshold_flags_nothing():
    corr = correlation_matrix(planted_returns(), min_periods=30)
    assert correlated_clusters(corr, WEIGHTS, threshold=0.99) == []


def test_cluster_order_puts_group_members_next_to_each_other():
    order = cluster_order(correlation_matrix(planted_returns(), min_periods=30))
    a_positions = sorted(order.index(name) for name in ["A1", "A2", "A3"])
    assert a_positions == list(range(a_positions[0], a_positions[0] + 3))
    assert abs(order.index("B1") - order.index("B2")) == 1


def test_pair_without_enough_shared_history_does_not_crash():
    returns = planted_returns()
    returns.loc[returns.index[20:], "C"] = np.nan  # only 20 days of data
    corr = correlation_matrix(returns, min_periods=30)
    assert corr["C"].drop("C").isna().all()
    clusters = correlated_clusters(corr, WEIGHTS, threshold=0.7)
    assert all("C" not in cluster.members for cluster in clusters)


def test_opposite_pairs_are_listed_most_negative_first():
    returns = planted_returns()
    returns["HEDGE"] = -returns["A1"] + np.random.default_rng(9).normal(0, 0.002, len(returns))
    pairs = opposite_pairs(correlation_matrix(returns, min_periods=30), threshold=0.5)
    assert {frozenset(p[:2]) for p in pairs} == {frozenset(("A1", "HEDGE")), frozenset(("A2", "HEDGE")),
                                                 frozenset(("A3", "HEDGE"))}
    assert pairs[0][2] <= pairs[-1][2] < -0.5


def test_rolling_correlation_matches_direct_calculation():
    returns = planted_returns()
    rolling = rolling_correlation(returns["A1"], returns["B1"], window=126)
    direct = returns["A1"].tail(126).corr(returns["B1"].tail(126))
    assert rolling.iloc[-1] == pytest.approx(direct)
    assert rolling.index[0] == returns.index[125]


# ── Holdings that are themselves factor inputs ───────────────────────────────
def test_every_source_type_declares_its_ticker_fields():
    assert set(SOURCE_TICKER_FIELDS) == set(SOURCE_TYPES)


def test_factor_input_tickers_follow_the_mode():
    registry = {
        "factor_data_modes": {"french": {}, "etf": {"proxy_key": "etf_proxy", "unavailable_sources": ["french"]}},
        "factors": {
            "MKT": {"source": "french", "dataset": "ff", "column": "Mkt-RF",
                    "etf_proxy": {"source": "etf", "ticker": "VTI"}},
            "SMB": {"source": "french", "dataset": "ff", "column": "SMB",
                    "etf_proxy": {"source": "etf_spread", "long": "IWM", "short": "IWB"}},
            "XLU": {"source": "etf", "ticker": "XLU"},
        },
    }
    assert factor_input_tickers(registry, ["MKT", "SMB", "XLU"], "french") == {"XLU": ["XLU"]}
    assert factor_input_tickers(registry, ["MKT", "SMB", "XLU"], "etf") == {
        "VTI": ["MKT"], "IWM": ["SMB"], "IWB": ["SMB"], "XLU": ["XLU"]}
