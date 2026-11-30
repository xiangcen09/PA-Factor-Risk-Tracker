"""Shared helpers for downloads: parquet caching and gentle retries."""

import time
from pathlib import Path
from typing import Callable

import pandas as pd


def load_or_build(path: Path, build: Callable[[], pd.DataFrame], refresh: bool = False) -> pd.DataFrame:
    """Return the cached table at `path`; if missing (or refresh=True), call `build()` and save it.

    Caching matters because data sources are slow and some (yfinance) rate-limit us.
    """
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    frame = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return frame


def with_retries(action: Callable, attempts: int = 3, first_wait_seconds: float = 2.0):
    """Run `action()`, retrying with a growing pause (2s, 4s, ...) if it raises."""
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(first_wait_seconds * 2 ** (attempt - 1))
