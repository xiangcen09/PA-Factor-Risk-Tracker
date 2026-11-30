"""Snapshot storage: save, same-day replace, drift table; and a real snapshot from the analysis."""

import pandas as pd
import pytest

from src.data.snapshots import drift_table, has_snapshot, load_snapshots, save_snapshot


def rows(as_of, mkt_beta, model="FF7"):
    return pd.DataFrame({
        "as_of": pd.Timestamp(as_of), "model": model, "mode": "french", "frequency": "daily",
        "kind": ["exposure", "exposure", "metric"], "name": ["MKT", "SMB", "volatility"],
        "value": [mkt_beta, 0.1, 0.12], "last_factor_date": pd.Timestamp("2026-09-30"),
    })


def test_save_load_and_same_day_replace(tmp_path):
    path = tmp_path / "snapshots.parquet"
    assert load_snapshots(path).empty
    save_snapshot(rows("2026-11-27", 0.55), path)
    save_snapshot(rows("2026-11-28", 0.60), path)
    save_snapshot(rows("2026-11-28", 0.62), path)  # re-run the same day: replaces, doesn't duplicate
    snapshots = load_snapshots(path)
    assert len(snapshots) == 6
    assert has_snapshot("2026-11-28", "FF7", "french", "daily", path)
    assert not has_snapshot("2026-11-29", "FF7", "french", "daily", path)

    drift = drift_table(snapshots, "FF7", "french", "daily", "exposure")
    assert list(drift.index) == [pd.Timestamp("2026-11-27"), pd.Timestamp("2026-11-28")]
    assert drift.loc["2026-11-28", "MKT"] == pytest.approx(0.62)


def test_different_settings_are_kept_apart(tmp_path):
    path = tmp_path / "snapshots.parquet"
    save_snapshot(rows("2026-11-28", 0.60, model="FF7"), path)
    save_snapshot(rows("2026-11-28", 0.70, model="CAPM"), path)
    snapshots = load_snapshots(path)
    assert drift_table(snapshots, "CAPM", "french", "daily", "exposure").loc["2026-11-28", "MKT"] == 0.70
    assert drift_table(snapshots, "FF5", "french", "daily", "exposure").empty


@pytest.mark.network
def test_real_snapshot_from_the_analysis(tmp_path, monkeypatch):
    monkeypatch.setenv("RISK_TRACKER_SNAPSHOTS", str(tmp_path / "snapshots.parquet"))
    from src.snapshot import take_snapshot
    snapshot = take_snapshot(refresh=False)
    kinds = set(snapshot["kind"])
    assert kinds == {"exposure", "metric", "weight", "currency"}
    weights = snapshot[snapshot["kind"] == "weight"]["value"]
    assert weights.sum() == pytest.approx(1.0)
    assert len(load_snapshots()) == len(snapshot)
