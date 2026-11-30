"""Personal *.local.yaml overrides are merged on top of the shared config."""

import src.config as config


def test_merge_is_key_by_key():
    base = {"positions_source": "csv", "regression": {"daily": {"window": 252, "rolling_window": 126}}}
    local = {"positions_source": "flex", "regression": {"daily": {"window": 504}}}
    merged = config.merge(base, local)
    assert merged["positions_source"] == "flex"
    assert merged["regression"]["daily"] == {"window": 504, "rolling_window": 126}  # untouched key kept


def test_local_file_overrides_shared_file(tmp_path, monkeypatch):
    (tmp_path / "settings.yaml").write_text("positions_source: csv\nbase_currency: CAD\n")
    (tmp_path / "settings.local.yaml").write_text("positions_source: flex\n")
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(config, "USE_LOCAL_OVERRIDES", True)
    assert config.load_yaml("settings.yaml") == {"positions_source": "flex", "base_currency": "CAD"}
    monkeypatch.setattr(config, "USE_LOCAL_OVERRIDES", False)
    assert config.load_yaml("settings.yaml")["positions_source"] == "csv"
