"""Store exposure snapshots over time (one parquet file, long format) and read them back.

Long format (one row per number) so new factors or holdings simply add rows:
    as_of, model, mode, frequency, kind, name, value, last_factor_date
kind: exposure (portfolio beta per factor) | metric | weight (per holding) | currency
"""

import os
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_settings

KEY = ["as_of", "model", "mode", "frequency"]   # one snapshot per day per settings


def snapshots_path() -> Path:
    """From settings.yaml; the RISK_TRACKER_SNAPSHOTS environment variable overrides it (tests use this)."""
    override = os.environ.get("RISK_TRACKER_SNAPSHOTS")
    return Path(override) if override else PROJECT_ROOT / load_settings()["paths"]["snapshots"]


def load_snapshots(path: Path | None = None) -> pd.DataFrame:
    path = path or snapshots_path()
    if not path.exists():
        return pd.DataFrame(columns=KEY + ["kind", "name", "value", "last_factor_date"])
    return pd.read_parquet(path)


def save_snapshot(rows: pd.DataFrame, path: Path | None = None) -> None:
    """Add a snapshot, replacing any earlier one with the same day and settings."""
    path = path or snapshots_path()
    existing = load_snapshots(path)
    if not existing.empty:
        keys = rows[KEY].drop_duplicates()
        same = existing.merge(keys, on=KEY, how="left", indicator=True)["_merge"] == "both"
        existing = existing[~same.to_numpy()]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([existing, rows], ignore_index=True).to_parquet(path, index=False)


def has_snapshot(as_of, model: str, mode: str, frequency: str, path: Path | None = None) -> bool:
    snapshots = load_snapshots(path)
    if snapshots.empty:
        return False
    match = ((snapshots["as_of"] == pd.Timestamp(as_of)) & (snapshots["model"] == model)
             & (snapshots["mode"] == mode) & (snapshots["frequency"] == frequency))
    return bool(match.any())


def drift_table(snapshots: pd.DataFrame, model: str, mode: str, frequency: str, kind: str) -> pd.DataFrame:
    """Dates x names for one kind of number, for one settings combination."""
    subset = snapshots[(snapshots["model"] == model) & (snapshots["mode"] == mode)
                       & (snapshots["frequency"] == frequency) & (snapshots["kind"] == kind)]
    if subset.empty:
        return pd.DataFrame()
    return subset.pivot_table(index="as_of", columns="name", values="value", aggfunc="last").sort_index()
