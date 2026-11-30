"""Orthogonalize factor groups (e.g. sector ETFs) against the academic factors.

Why: sector ETFs move 0.7-0.9 with the market. Placed raw next to MKT, they double-count the
market and make every beta unstable. So each sector's return is replaced by its *residual*: the
part the academic factors can't explain ("energy, beyond what market, value, etc. already capture").

Because the residuals are uncorrelated with the academic factors over the same dates, adding or
removing them leaves the academic betas exactly unchanged (the Frisch-Waugh-Lovell theorem).
"""

import numpy as np
import pandas as pd

ENABLED_PREFIX = "enabled_"


def orthogonalization_targets(registry: dict, factor_ids: list[str]) -> dict[str, list[str]]:
    """{factor to residualize: [factors it is residualized against]}, among the active factor_ids.

    Read from the YAML: a group with `orthogonalize: true` and `orthogonalize_against: enabled_<group>`
    is residualized against the active factors of <group>.
    """
    targets = {}
    for factor_id in factor_ids:
        group = registry["groups"][registry["factors"][factor_id]["group"]]
        if not group.get("orthogonalize"):
            continue
        against = group.get("orthogonalize_against", "")
        if not against.startswith(ENABLED_PREFIX):
            raise ValueError(f"orthogonalize_against must look like 'enabled_<group>', got {against!r}")
        base_group = against[len(ENABLED_PREFIX):]
        targets[factor_id] = [base for base in factor_ids if registry["factors"][base]["group"] == base_group]

    for target, bases in targets.items():
        chained = [base for base in bases if base in targets]
        if chained:
            raise ValueError(f"{target} is orthogonalized against {chained}, which are orthogonalized themselves")
    return targets


def residualization_coefficients(factors: pd.DataFrame, targets: dict[str, list[str]]) -> dict[str, pd.Series]:
    """For each target: its regression on its bases (plus a constant) over the rows given.

    {target: Series indexed ["const", base1, base2, ...]}. Rows must have no gaps.
    """
    if factors.isna().any().any():
        raise ValueError("residualize needs complete rows; pass factors.dropna() for the window")
    constant = np.ones((len(factors), 1))

    # Targets sharing the same bases (e.g. all 11 sectors vs. the academic set) get one solve.
    by_bases: dict[tuple, list[str]] = {}
    for target, bases in targets.items():
        if target in factors.columns:
            by_bases.setdefault(tuple(bases), []).append(target)

    result = {}
    for bases, columns in by_bases.items():
        regressors = np.hstack([constant, factors[list(bases)].to_numpy()])
        solved, *_ = np.linalg.lstsq(regressors, factors[columns].to_numpy(), rcond=None)
        for i, target in enumerate(columns):
            result[target] = pd.Series(solved[:, i], index=["const", *bases])
    return result


def column_groups(columns: list[str], targets: dict[str, list[str]]) -> list[tuple[list[int], list[int]]]:
    """[(base column positions, target column positions)], one entry per distinct set of bases."""
    position = {column: i for i, column in enumerate(columns)}
    by_bases: dict[tuple, list[int]] = {}
    for target, bases in targets.items():
        if target in position:
            by_bases.setdefault(tuple(bases), []).append(position[target])
    return [([position[b] for b in bases], targets_at) for bases, targets_at in by_bases.items()]


def residualize_array(values: np.ndarray, groups: list[tuple[list[int], list[int]]]) -> np.ndarray:
    """Numpy core of `residualize` (fast enough to run inside every rolling window)."""
    result = values.copy()
    constant = np.ones((len(values), 1))
    for bases, targets_at in groups:
        regressors = np.hstack([constant, values[:, bases]])
        solved, *_ = np.linalg.lstsq(regressors, values[:, targets_at], rcond=None)
        result[:, targets_at] = values[:, targets_at] - regressors @ solved
    return result


def residualize(factors: pd.DataFrame, targets: dict[str, list[str]]) -> pd.DataFrame:
    """Replace each target column by its residual from regressing it on its bases (plus a constant).

    Done on exactly the rows given, so pass the regression window. Rows must have no gaps.
    """
    if factors.isna().any().any():
        raise ValueError("residualize needs complete rows; pass factors.dropna() for the window")
    groups = column_groups(list(factors.columns), targets)
    return pd.DataFrame(residualize_array(factors.to_numpy(dtype=float), groups),
                        index=factors.index, columns=factors.columns)


def to_raw_betas(betas: pd.Series, coefficients: dict[str, pd.Series]) -> pd.Series:
    """Betas on residualized factors -> the same exposure expressed on the raw factors.

    beta_a·a + beta_s·(s - c - gamma·a) = (beta_a - beta_s·gamma)·a + beta_s·s - beta_s·c.
    So academic betas absorb -beta_s x gamma; sector betas are unchanged; the constant only
    shifts alpha (dropped here). Used to apply today's exposures to historical factor moves.
    """
    raw = betas.astype(float).copy()
    for target, gamma in coefficients.items():
        if target not in betas.index:
            continue
        for base in gamma.index[1:]:
            if base in raw.index:
                raw[base] -= betas[target] * gamma[base]
    return raw
