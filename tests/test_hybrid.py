"""Hybrid factor mode: French history, continued by calibrated ETF estimates for strong proxies."""

import numpy as np
import pandas as pd
import pytest

from src.data.factors import FactorDataSources, build_factor_returns, estimated_after, resolve_specs

N = 600
DATES = pd.bdate_range("2023-01-02", periods=N)
LAST_FRENCH = DATES[499]  # French stops here; the last 100 days must be estimated

RNG = np.random.default_rng(0)
STRONG_PROXY = RNG.normal(0, 0.01, N)
WEAK_PROXY = RNG.normal(0, 0.01, N)
# The French factor = 0.0002 + 0.8 x the strong proxy (+ a little noise): corr ~0.99.
FRENCH_STRONG = 0.0002 + 0.8 * STRONG_PROXY + RNG.normal(0, 0.001, N)
FRENCH_WEAK = 0.3 * WEAK_PROXY + RNG.normal(0, 0.01, N)  # corr ~0.29

REGISTRY = {
    "factor_data_modes": {
        "hybrid": {
            "risk_free": {"source": "splice", "base": {"source": "french", "dataset": "ff", "column": "RF"},
                          "extension": {"source": "yield", "ticker": "^IRX"}},
            "splice_key": "etf_proxy", "min_proxy_correlation": 0.75, "calibration_days": 504,
            "unavailable_sources": ["french"],
        },
    },
    "default_factor_data": "hybrid",
    "factors": {
        "STRONG": {"source": "french", "dataset": "ff", "column": "STRONG",
                   "etf_proxy": {"source": "etf_spread", "long": "S_LONG", "short": "S_SHORT"}},
        "WEAK": {"source": "french", "dataset": "ff", "column": "WEAK",
                 "etf_proxy": {"source": "etf_spread", "long": "W_LONG", "short": "W_SHORT"}},
        "NOPROXY": {"source": "french", "dataset": "ff", "column": "NOPROXY"},
        "SECTOR": {"source": "etf", "ticker": "XLK"},
    },
}


def prices_from(returns):
    return pd.Series(100 * np.cumprod(1 + np.concatenate([[0.0], returns[1:]])), index=DATES)


class FakeSources(FactorDataSources):
    def __init__(self):
        super().__init__(registry=REGISTRY, mode="hybrid")

    def french(self, dataset_key):
        frame = pd.DataFrame({"STRONG": FRENCH_STRONG, "WEAK": FRENCH_WEAK, "NOPROXY": RNG.normal(0, 0.01, N),
                              "RF": np.full(N, 0.0001)}, index=DATES)
        return frame.loc[:LAST_FRENCH]

    def closes(self, ticker):
        flat = np.zeros(N)
        paths = {"S_LONG": STRONG_PROXY, "S_SHORT": flat, "W_LONG": WEAK_PROXY, "W_SHORT": flat,
                 "XLK": RNG.normal(0, 0.01, N)}
        if ticker == "^IRX":
            return pd.Series(np.full(N, 5.04), index=DATES)
        return prices_from(paths[ticker])


def test_only_strong_proxies_are_spliced_and_others_dropped():
    specs, dropped = resolve_specs(REGISTRY, ["STRONG", "WEAK", "NOPROXY", "SECTOR"], "hybrid", FakeSources())
    assert specs["STRONG"]["source"] == "splice"
    assert specs["SECTOR"]["source"] == "etf"     # non-French factors are untouched
    assert dropped == ["WEAK", "NOPROXY"]


def test_french_history_is_kept_exactly():
    matrix = build_factor_returns(["STRONG"], FakeSources())
    real = matrix.loc[:LAST_FRENCH, "STRONG"]
    np.testing.assert_allclose(real.to_numpy(), FRENCH_STRONG[:500])


def test_recent_months_are_calibrated_estimates_on_the_french_scale():
    matrix = build_factor_returns(["STRONG"], FakeSources())
    estimated = matrix.loc[matrix.index > LAST_FRENCH, "STRONG"]
    assert len(estimated) == 100
    # Fitted base = a + b x proxy should recover a ~ 0.0002, b ~ 0.8.
    truth = 0.0002 + 0.8 * STRONG_PROXY[500:]
    np.testing.assert_allclose(estimated.to_numpy(), truth, atol=3e-4)


def test_risk_free_is_spliced_too_and_last_real_dates_are_reported():
    sources = FakeSources()
    risk_free = sources.risk_free()
    assert risk_free.index.max() == DATES[-1]
    assert risk_free.loc[LAST_FRENCH] == pytest.approx(0.0001)
    assert risk_free.iloc[-1] == pytest.approx(1.0504 ** (1 / 252) - 1)

    specs, _ = resolve_specs(REGISTRY, ["STRONG", "SECTOR"], "hybrid", sources)
    marks = estimated_after({**specs, "rf": REGISTRY["factor_data_modes"]["hybrid"]["risk_free"]}, sources)
    assert marks == {"STRONG": LAST_FRENCH, "rf": LAST_FRENCH}


@pytest.mark.network
def test_real_hybrid_mode():
    from src.models.analysis import load_factor_setup, regress_tickers
    setup = load_factor_setup("FF7", "hybrid")
    assert setup.dropped == ["RMW", "CMA", "MOM", "STREV"]
    french = load_factor_setup("FF7", "french")
    assert setup.last_date > french.last_date                          # current, like ETF mode
    on_french_dates = setup.factors["MKT"].reindex(french.factors.index).dropna()
    pd.testing.assert_series_equal(on_french_dates, french.factors["MKT"].reindex(on_french_dates.index))
    spy = regress_tickers(["SPY"], model="FF7", mode="hybrid")["SPY"]
    assert 0.95 <= spy.betas["MKT"] <= 1.05 and spy.r_squared > 0.95
