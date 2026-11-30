"""Load the YAML config files in config/. The single place that knows where config lives.

Personal overrides: for any config/<name>.yaml, an optional config/<name>.local.yaml (gitignored)
is merged on top, key by key. Shared defaults stay generic; your own choices (IBKR as the positions
source, proxies for your holdings) live in the local files and never get committed.
"""

import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
USE_LOCAL_OVERRIDES = True  # tests switch this off so results don't depend on one person's setup


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge(base: dict, override: dict) -> dict:
    """Override wins; nested dicts are merged key by key rather than replaced."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(file_name: str) -> dict:
    values = _read(CONFIG_DIR / file_name)
    local = CONFIG_DIR / file_name.replace(".yaml", ".local.yaml")
    if USE_LOCAL_OVERRIDES and local.exists():
        values = merge(values, _read(local))
    return values


def load_settings() -> dict:
    return load_yaml("settings.yaml")


def load_factor_registry() -> dict:
    return load_yaml("factors.yaml")


def load_ticker_map() -> dict:
    return load_yaml("ticker_map.yaml")


def load_stress_scenarios() -> dict:
    return load_yaml("stress_scenarios.yaml").get("scenarios") or {}


def load_env(path: Path | None = None) -> dict[str, str]:
    """Read KEY=VALUE lines from .env (secrets live only there). Never print what this returns.

    Values already set in the process environment win, so a scheduler can inject them instead.
    """
    path = path or PROJECT_ROOT / ".env"
    values: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    values.update({key: value for key, value in os.environ.items() if key in values})
    return values


def cache_dir() -> Path:
    """Folder for all downloaded data (parquet). Created if missing."""
    path = PROJECT_ROOT / load_settings()["paths"]["cache_dir"]
    path.mkdir(parents=True, exist_ok=True)
    return path
