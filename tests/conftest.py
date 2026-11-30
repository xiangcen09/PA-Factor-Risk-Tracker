"""Shared test setup."""

import pytest

import src.config as config


@pytest.fixture(autouse=True)
def shared_config_only(monkeypatch):
    """Tests use only the shared config: no personal *.local.yaml overrides.

    So they run on the sample CSV portfolio, never anyone's real IBKR account, and give the same
    results on every machine. Flex tests pick the source explicitly and use tests/fixtures/.
    """
    monkeypatch.setattr(config, "USE_LOCAL_OVERRIDES", False)


@pytest.fixture(autouse=True)
def private_holdings_file(tmp_path, monkeypatch):
    """Manual-entry tests read and write a temporary holdings file, never data/holdings.yaml."""
    monkeypatch.setenv("RISK_TRACKER_HOLDINGS", str(tmp_path / "holdings.yaml"))
