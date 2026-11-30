"""Turn today's analysis into a snapshot: the numbers worth tracking as the portfolio changes.

Rolling betas hold today's weights fixed and look back; snapshots record what the ACTUAL portfolio
looked like each day, so they show drift from trading as well as from markets.
"""

import pandas as pd

from src.models.analysis import PortfolioAnalysis
from src.models.risk_report import RiskReport


def build_snapshot(analysis: PortfolioAnalysis, risk: RiskReport, as_of) -> pd.DataFrame:
    split = risk.decomposition
    metrics = {
        "nlv": risk.nlv,
        "volatility": split.total_vol if split else None,
        "factor_share": split.factor_share if split else None,
        "specific_share": split.specific_share if split else None,
        "effective_bets_weight": risk.effective_bets_weight,
        "effective_bets_risk": risk.effective_bets_risk,
        "gross_exposure": risk.gross_exposure,
        "net_exposure": risk.net_exposure,
        "beta_adjusted_exposure": risk.beta_adjusted_exposure,
        "uncovered_weight": analysis.uncovered_weight,
    }
    parts = [
        ("exposure", analysis.exposures.to_dict()),
        ("metric", {name: value for name, value in metrics.items() if value is not None}),
        ("weight", analysis.weights["weight"].dropna().to_dict()),
        ("currency", analysis.currency_exposure.to_dict()),
    ]
    rows = [{"kind": kind, "name": name, "value": float(value)} for kind, values in parts for name, value in values.items()]
    table = pd.DataFrame(rows)
    table.insert(0, "frequency", analysis.frequency)
    table.insert(0, "mode", analysis.mode)
    table.insert(0, "model", analysis.model)
    table.insert(0, "as_of", pd.Timestamp(as_of).normalize())
    table["last_factor_date"] = analysis.last_factor_date
    return table
