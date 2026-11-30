"""OLS on excess returns with Newey-West (HAC) standard errors; rolling betas.

Newey-West standard errors allow for autocorrelation and changing volatility in daily returns,
which plain OLS t-stats ignore (they would look too significant).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS

from src.models.orthogonalize import column_groups, residualize_array

ASSET_COLUMN = "__asset__"


@dataclass(frozen=True)
class RegressionSpec:
    """Regression settings for one return frequency (counts are in periods: days or weeks)."""

    window: int
    rolling_window: int
    newey_west_lags: int
    min_observations: int
    absolute_min_observations: int
    periods_per_year: int

    @classmethod
    def from_settings(cls, settings: dict, frequency: str | None = None) -> "RegressionSpec":
        regression = settings["regression"]
        frequency = frequency or regression["return_frequency"]
        per_frequency = regression[frequency]
        return cls(
            window=per_frequency["window"],
            rolling_window=per_frequency["rolling_window"],
            newey_west_lags=per_frequency["newey_west_lags"],
            min_observations=per_frequency["min_observations"],
            absolute_min_observations=regression["absolute_min_observations"],
            periods_per_year=per_frequency["periods_per_year"],
        )


@dataclass
class RegressionResult:
    alpha: float            # annualized (per-period alpha x periods per year)
    alpha_t: float
    betas: pd.Series        # one per factor
    t_stats: pd.Series      # Newey-West t-stat per beta
    r_squared: float
    n_obs: int
    start: pd.Timestamp
    end: pd.Timestamp
    method: str = "ols"     # "ols", or "ridge" (penalized betas then have no t-stat)


def align(excess: pd.Series, factors: pd.DataFrame) -> pd.DataFrame:
    """Asset and factor returns on the dates where all of them have a value."""
    return pd.concat([excess.rename(ASSET_COLUMN), factors], axis=1, join="inner").dropna()


def ridge_solve(regressors: pd.DataFrame, target: pd.Series, penalties: pd.Series) -> pd.Series:
    """Closed-form ridge: minimize squared errors + sum(lambda_j x beta_j^2).

    `penalties` is dimensionless per column (0 = not penalized, e.g. the constant and academic
    factors). It is scaled by each column's sum of squares, so for a factor that doesn't overlap
    with others, beta shrinks by 1 / (1 + penalty). Solved as least squares on an augmented
    system, which is numerically stable even when factors are nearly collinear.
    """
    x = regressors.to_numpy()
    scaled = penalties.reindex(regressors.columns).fillna(0.0).to_numpy() * (x ** 2).sum(axis=0)
    augmented_x = np.vstack([x, np.diag(np.sqrt(scaled))])
    augmented_y = np.concatenate([target.to_numpy(), np.zeros(len(scaled))])
    coefficients, *_ = np.linalg.lstsq(augmented_x, augmented_y, rcond=None)
    return pd.Series(coefficients, index=regressors.columns)


def penalty_vector(columns, ridge_penalty: float, penalized) -> pd.Series:
    return pd.Series({column: ridge_penalty if column in set(penalized) else 0.0 for column in columns})


def run_regression(excess: pd.Series, factors: pd.DataFrame, spec: RegressionSpec,
                   ridge_penalty: float = 0.0, penalized: tuple | list = ()) -> RegressionResult:
    """Regress one asset's excess returns on the factor returns (all shared dates given).

    With ridge_penalty > 0, the `penalized` factors' betas are shrunk (ridge). Their t-stats are
    left blank: ridge estimates are biased on purpose, so the usual t-stat doesn't apply.
    Unpenalized betas keep their OLS values and Newey-West t-stats; when the penalized factors
    are orthogonalized, ridge leaves those betas unchanged.
    """
    data = align(excess, factors)
    regressors = sm.add_constant(data[factors.columns], has_constant="add")
    fit = sm.OLS(data[ASSET_COLUMN], regressors).fit(
        cov_type="HAC", cov_kwds={"maxlags": spec.newey_west_lags})
    params, t_values, r_squared, method = fit.params, fit.tvalues.copy(), fit.rsquared, "ols"

    penalized = [factor for factor in penalized if factor in factors.columns]
    if ridge_penalty > 0 and penalized:
        params = ridge_solve(regressors, data[ASSET_COLUMN], penalty_vector(regressors.columns, ridge_penalty, penalized))
        residuals = data[ASSET_COLUMN] - regressors @ params
        demeaned = data[ASSET_COLUMN] - data[ASSET_COLUMN].mean()
        r_squared = 1 - (residuals ** 2).sum() / (demeaned ** 2).sum()
        t_values[penalized] = np.nan
        method = "ridge"

    return RegressionResult(
        alpha=params["const"] * spec.periods_per_year,
        alpha_t=t_values["const"],
        betas=params.drop("const"),
        t_stats=t_values.drop("const"),
        r_squared=r_squared,
        n_obs=int(fit.nobs),
        start=data.index.min(),
        end=data.index.max(),
        method=method,
    )


def significance_stars(t_stat: float) -> str:
    """'**' for |t| >= 2.58 (1% level), '*' for |t| >= 1.96 (5% level), else ''."""
    if t_stat is None or np.isnan(t_stat):
        return ""
    if abs(t_stat) >= 2.58:
        return "**"
    if abs(t_stat) >= 1.96:
        return "*"
    return ""


def results_table(results: dict[str, RegressionResult]) -> pd.DataFrame:
    """One row per name: alpha, then beta / t-stat / stars per factor, then fit statistics."""
    rows = {}
    for name, result in results.items():
        row = {"alpha": result.alpha, "alpha_t": result.alpha_t,
               "alpha_stars": significance_stars(result.alpha_t)}
        for factor in result.betas.index:
            row[factor] = result.betas[factor]
            row[f"{factor}_t"] = result.t_stats[factor]
            row[f"{factor}_stars"] = significance_stars(result.t_stats[factor])
        row.update({"r_squared": result.r_squared, "n_obs": result.n_obs,
                    "start": result.start.date(), "end": result.end.date()})
        rows[name] = row
    return pd.DataFrame(rows).T


def rolling_betas(excess: pd.Series, factors: pd.DataFrame, window: int,
                  orthogonalize: dict[str, list[str]] | None = None,
                  ridge_penalty: float = 0.0, penalized: tuple | list = ()) -> pd.DataFrame:
    """Betas from the same regression on a rolling window, one row per end date.

    Rows before the first full window are NaN. Only point estimates (no t-stats): these feed
    time-series charts showing how exposures drift.

    `orthogonalize` ({target: bases}) residualizes those factors inside every window, so toggling
    sectors never moves the academic rolling betas. Runs on numpy arrays: ~2,000 windows per call.
    """
    data = align(excess, factors)
    columns = list(factors.columns)
    if len(data) < window:
        return pd.DataFrame(np.nan, index=data.index, columns=columns)

    if not orthogonalize and ridge_penalty == 0:  # plain OLS: statsmodels' vectorized path
        regressors = sm.add_constant(data[columns], has_constant="add")
        fit = RollingOLS(data[ASSET_COLUMN], regressors, window=window).fit(params_only=True)
        return fit.params.drop(columns="const")

    groups = column_groups(columns, orthogonalize or {})
    x_all, y_all = data[columns].to_numpy(dtype=float), data[ASSET_COLUMN].to_numpy(dtype=float)
    penalty = np.array([0.0] + [ridge_penalty if c in set(penalized) else 0.0 for c in columns])
    betas = np.full((len(data), len(columns)), np.nan)
    for end in range(window, len(data) + 1):
        x = x_all[end - window:end]
        if groups:
            x = residualize_array(x, groups)
        regressors = np.hstack([np.ones((window, 1)), x])
        # Ridge as an augmented least-squares problem (penalty 0 everywhere = plain OLS).
        scaled = penalty * (regressors ** 2).sum(axis=0)
        augmented_x = np.vstack([regressors, np.diag(np.sqrt(scaled))])
        augmented_y = np.concatenate([y_all[end - window:end], np.zeros(len(scaled))])
        solved, *_ = np.linalg.lstsq(augmented_x, augmented_y, rcond=None)
        betas[end - 1] = solved[1:]
    return pd.DataFrame(betas, index=data.index, columns=columns)
