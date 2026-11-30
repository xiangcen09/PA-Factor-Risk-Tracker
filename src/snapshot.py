"""Save today's exposure snapshot (default settings). Schedule it to build an exposure-drift history.

    uv run python -m src.snapshot               # refresh data, then save
    uv run python -m src.snapshot --no-refresh  # use cached data

Windows Task Scheduler example (daily after the US close), action:
    Program:   uv
    Arguments: run python -m src.snapshot
    Start in:  <this project folder>
"""

import argparse

import pandas as pd

from src.data.refresh import refresh_all_data
from src.data.snapshots import save_snapshot, snapshots_path
from src.models.analysis import analyze_portfolio
from src.models.risk_report import build_risk_report
from src.models.snapshot import build_snapshot


def take_snapshot(refresh: bool = True) -> pd.DataFrame:
    if refresh:
        for item, error in refresh_all_data().items():
            print(f"  download failed: {item}: {error}")
    analysis = analyze_portfolio()
    rows = build_snapshot(analysis, build_risk_report(analysis), as_of=pd.Timestamp.today())
    save_snapshot(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-refresh", action="store_true", help="don't re-download data first")
    rows = take_snapshot(refresh=not parser.parse_args().no_refresh)
    first = rows.iloc[0]
    print(f"Saved snapshot for {first['as_of'].date()} ({first['model']}, {first['mode']}, {first['frequency']}): "
          f"{len(rows)} numbers -> {snapshots_path()}")
