"""Collinearity diagnostics: do the factors overlap so much that their betas are unstable?

Orthogonalized sectors are uncorrelated with the academic factors, but can still overlap with
each other: the 11 sectors add up to roughly the market, so once the market is removed,
what's left of them is partly redundant.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CollinearityReport:
    condition_number: float     # whole factor set; large = some combination is nearly redundant
    vifs: pd.Series             # per factor: how much its beta's variance is inflated by overlap
    max_vif: float
    max_condition_number: float

    @property
    def high_vifs(self) -> pd.Series:
        return self.vifs[self.vifs > self.max_vif].sort_values(ascending=False)

    @property
    def is_high(self) -> bool:
        return self.condition_number > self.max_condition_number or not self.high_vifs.empty


def diagnose(factors: pd.DataFrame, max_vif: float, max_condition_number: float) -> CollinearityReport:
    """Condition number and VIFs of the factor returns (rows = the regression window).

    Both come from the correlation matrix, i.e. after putting every factor on the same scale.
    VIF_j = 1 / (1 - R^2 of factor j regressed on all the others) = j-th diagonal of the
    inverse correlation matrix. VIF 1 = no overlap; 10 = 90% of it is explained by the others.
    """
    correlation = factors.corr().to_numpy()
    eigenvalues = np.linalg.eigvalsh(correlation)
    smallest = max(eigenvalues.min(), 1e-12)
    condition_number = float(np.sqrt(eigenvalues.max() / smallest))
    vifs = pd.Series(np.diag(np.linalg.pinv(correlation)), index=factors.columns)
    return CollinearityReport(condition_number, vifs, max_vif, max_condition_number)
