"""Phase 0 smoke test: the project skeleton and factor registry load correctly."""

from pathlib import Path

import yaml

FACTORS_YAML = Path(__file__).resolve().parent.parent / "config" / "factors.yaml"


def load_registry():
    with open(FACTORS_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_default_model_is_a_defined_preset():
    registry = load_registry()
    assert registry["default_model"] in registry["models"]


def test_every_preset_factor_exists_in_registry():
    # A model preset that names a factor missing from `factors:` would break regressions later.
    registry = load_registry()
    for model_name, factor_ids in registry["models"].items():
        for factor_id in factor_ids:
            assert factor_id in registry["factors"], f"{model_name} uses unknown factor {factor_id}"
