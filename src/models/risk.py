"""Risk math: correlations and clusters, variance decomposition, effective bets, FX split.

Ten holdings that all move together are closer to one big bet than to ten. These functions find
such groups, split portfolio risk into its sources, and count how many independent bets there are.
Pure math on return tables; analysis.py decides which returns to feed in.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform


def correlation_matrix(returns: pd.DataFrame, min_periods: int) -> pd.DataFrame:
    """Pairwise correlations, each pair on the dates both have (needs min_periods shared dates)."""
    return returns.corr(min_periods=min_periods)


def _distances(corr: pd.DataFrame) -> np.ndarray:
    """Condensed distance matrix, distance = 1 - correlation (0 = identical, 1 = unrelated, 2 = opposite).

    A pair with too little shared history (NaN) counts as unrelated.
    """
    distance = 1.0 - corr.fillna(0.0).to_numpy()
    np.fill_diagonal(distance, 0.0)
    distance = np.clip((distance + distance.T) / 2, 0.0, 2.0)  # exact symmetry for scipy
    return squareform(distance, checks=False)


def cluster_order(corr: pd.DataFrame) -> list[str]:
    """Order names so the ones that move together sit next to each other (for heatmaps)."""
    if len(corr) < 3:
        return list(corr.index)
    distances = _distances(corr)
    tree = optimal_leaf_ordering(linkage(distances, method="average"), distances)
    return list(corr.index[leaves_list(tree)])


@dataclass
class CorrelatedCluster:
    members: list[str]
    average_correlation: float      # mean of all pairwise correlations in the group
    min_correlation: float          # the weakest pair
    combined_weight: float          # sum of the members' portfolio weights (% of NLV)


def correlated_clusters(corr: pd.DataFrame, weights: pd.Series, threshold: float) -> list[CorrelatedCluster]:
    """Groups of 2+ names whose average pairwise correlation is at least `threshold`, biggest weight first.

    Average-linkage clustering, cut at distance 1 - threshold. Every merge inside a group joins
    sub-groups whose average cross-correlation is >= threshold, so the group's overall average
    pairwise correlation is >= threshold too.
    """
    if len(corr) < 2:
        return []
    tree = linkage(_distances(corr), method="average")
    labels = pd.Series(fcluster(tree, t=1.0 - threshold, criterion="distance"), index=corr.index)

    clusters = []
    for _label, members in labels.groupby(labels):
        names = list(members.index)
        if len(names) < 2:
            continue
        block = corr.loc[names, names].to_numpy()
        pairs = block[np.triu_indices(len(names), k=1)]
        clusters.append(CorrelatedCluster(
            members=names,
            average_correlation=float(np.nanmean(pairs)),
            min_correlation=float(np.nanmin(pairs)),
            combined_weight=float(weights.reindex(names).fillna(0).sum()),
        ))
    return sorted(clusters, key=lambda cluster: -abs(cluster.combined_weight))


def opposite_pairs(corr: pd.DataFrame, threshold: float) -> list[tuple[str, str, float]]:
    """Pairs with correlation <= -threshold (they partly hedge each other), most negative first."""
    names = list(corr.index)
    pairs = [(names[i], names[j], float(corr.iloc[i, j]))
             for i in range(len(names)) for j in range(i + 1, len(names))
             if corr.iloc[i, j] <= -threshold]
    return sorted(pairs, key=lambda pair: pair[2])


def rolling_correlation(first: pd.Series, second: pd.Series, window: int) -> pd.Series:
    """Correlation over a rolling window of shared dates, one value per window end."""
    both = pd.concat([first, second], axis=1, keys=["a", "b"], sort=True).dropna()
    return both["a"].rolling(window).corr(both["b"]).dropna()


# ── Variance decomposition ───────────────────────────────────────────────────
@dataclass
class VarianceDecomposition:
    """Portfolio variance (per period) split into factor and specific parts.

    contributions: each factor's share of TOTAL variance (Euler: beta_k x cov(factor_k, factor part)).
    They sum to factor_share. A negative share means that factor offsets the others (a hedge).
    """
    total_variance: float
    factor_variance: float
    specific_variance: float
    contributions: pd.Series
    periods_per_year: int

    def annualized_vol(self, variance: float) -> float:
        return float(np.sqrt(max(variance, 0.0) * self.periods_per_year))

    @property
    def total_vol(self) -> float:
        return self.annualized_vol(self.total_variance)

    @property
    def factor_share(self) -> float:
        return self.factor_variance / self.total_variance

    @property
    def specific_share(self) -> float:
        return self.specific_variance / self.total_variance


def variance_decomposition(portfolio: pd.Series, factors: pd.DataFrame, betas: pd.Series,
                           periods_per_year: int) -> VarianceDecomposition:
    """Split the portfolio's variance into what its factor betas explain and the rest.

    With OLS betas on the same dates, total = factor + specific exactly (the residual is
    uncorrelated with the fitted part). Specific is defined as total - factor, so it also
    absorbs the small cross term that appears with ridge betas.
    """
    data = pd.concat([portfolio.rename("__portfolio__"), factors[betas.index]], axis=1, sort=True).dropna()
    covariance = data[betas.index].cov()
    exposure = covariance @ betas                  # cov(factor_k, factor part of the portfolio)
    total = float(data["__portfolio__"].var())
    factor = float(betas @ exposure)
    return VarianceDecomposition(total, factor, total - factor, betas * exposure / total, periods_per_year)


def risk_contributions(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Each holding's share of portfolio variance (Euler): w_i x cov(r_i, portfolio) / var(portfolio).

    Shares sum to 1. Uses dates where every holding has a return. Differs from weight: a volatile
    or highly correlated name contributes more risk than its weight.
    """
    data = returns.dropna()
    w = weights.reindex(data.columns).fillna(0.0)
    covariance = data.cov()
    marginal = covariance @ w
    return w * marginal / float(w @ marginal)


# ── Effective number of bets ─────────────────────────────────────────────────
def effective_bets_by_weight(weights: pd.Series) -> float:
    """1 / sum of squared weight shares: 10 equal positions = 10 bets, ignoring correlation."""
    shares = weights.abs() / weights.abs().sum()
    return float(1.0 / (shares ** 2).sum())


def effective_bets_by_risk(covariance: pd.DataFrame, weights: pd.Series) -> float:
    """Meucci (2009): how evenly risk spreads over uncorrelated principal components.

    The covariance is split into principal portfolios (uncorrelated by construction); p_k is the
    share of portfolio variance from component k, and the count is exp(entropy of p).
    Equal uncorrelated positions -> N; positions that all move as one -> 1.
    """
    w = weights.reindex(covariance.index).fillna(0.0).to_numpy()
    eigenvalues, eigenvectors = np.linalg.eigh(covariance.to_numpy())
    variance_by_component = (eigenvectors.T @ w) ** 2 * np.clip(eigenvalues, 0.0, None)
    shares = variance_by_component / variance_by_component.sum()
    shares = shares[shares > 1e-12]
    return float(np.exp(-(shares * np.log(shares)).sum()))


# ── Currency: how much of base-currency risk is FX ───────────────────────────
@dataclass
class FxDecomposition:
    """Portfolio returns in the base currency split into asset moves, FX moves and a small cross term.

    base return = asset part (each holding in its own currency) + FX part (foreign weight x
    currency move) + cross (asset x currency). Contributions are Euler shares of base-currency
    variance and sum to 1. The FX-neutral volatility is what a fully hedged portfolio would have
    (ignoring hedging costs).
    """
    base_vol: float
    fx_neutral_vol: float
    contributions: pd.Series      # index: asset, fx, cross
    base_return: float            # compounded over the window
    fx_neutral_return: float
    n_obs: int


def fx_decomposition(local_returns: pd.Series, fx_part: pd.Series, base_returns: pd.Series,
                     periods_per_year: int) -> FxDecomposition:
    """Decompose portfolio base-currency returns, given its local and FX parts on the same dates."""
    data = pd.concat({"base": base_returns, "asset": local_returns, "fx": fx_part}, axis=1, sort=True).dropna()
    data["cross"] = data["base"] - data["asset"] - data["fx"]
    variance = data["base"].var()
    contributions = pd.Series({part: data[part].cov(data["base"]) / variance for part in ["asset", "fx", "cross"]})
    annualize = np.sqrt(periods_per_year)
    return FxDecomposition(
        base_vol=float(data["base"].std() * annualize),
        fx_neutral_vol=float(data["asset"].std() * annualize),
        contributions=contributions,
        base_return=float((1 + data["base"]).prod() - 1),
        fx_neutral_return=float((1 + data["asset"]).prod() - 1),
        n_obs=len(data),
    )
