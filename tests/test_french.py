"""Tests for the Ken French parser and cache."""

import pandas as pd
import pytest

from src.config import load_factor_registry
from src.data import french

# Mimics the real file layout: intro text, blank line, header, rows, blank, copyright.
# Uses Windows line endings and a padded column name, like the real files.
SAMPLE_FILE = (
    "This file was created by using the 202609 CRSP database.\r\n"
    "Some description, with a comma.\r\n"
    "\r\n"
    ",Mkt-RF,Mom   ,RF\r\n"
    "20260929,   1.25,   -0.50,    0.02\r\n"
    "20260930,  -0.26,  -99.99,    0.01\r\n"
    "\r\n"
    "Copyright 2026 Eugene F. Fama and Kenneth R. French\r\n"
)


def test_parse_converts_percent_to_decimals():
    table = french.parse_french_csv(SAMPLE_FILE)
    assert table.loc["2026-09-29", "Mkt-RF"] == pytest.approx(0.0125)
    assert table.loc["2026-09-30", "RF"] == pytest.approx(0.0001)


def test_parse_strips_column_names_and_dates():
    table = french.parse_french_csv(SAMPLE_FILE)
    assert list(table.columns) == ["Mkt-RF", "Mom", "RF"]
    assert list(table.index) == [pd.Timestamp("2026-09-29"), pd.Timestamp("2026-09-30")]


def test_parse_treats_sentinel_as_missing():
    table = french.parse_french_csv(SAMPLE_FILE)
    assert pd.isna(table.loc["2026-09-30", "Mom"])


def test_second_load_uses_cache(tmp_path, monkeypatch):
    calls = []

    def fake_download(file_name):
        calls.append(file_name)
        return SAMPLE_FILE

    monkeypatch.setattr(french, "download_french_csv_text", fake_download)
    first = french.get_french_file("Fake_File", tmp_path)
    second = french.get_french_file("Fake_File", tmp_path)
    pd.testing.assert_frame_equal(first, second, check_freq=False)
    assert calls == ["Fake_File"]  # downloaded once

    french.get_french_file("Fake_File", tmp_path, refresh=True)
    assert len(calls) == 2  # refresh forces a new download


@pytest.mark.network
def test_real_files_have_every_column_the_registry_uses(tmp_path):
    registry = load_factor_registry()
    french_factors = [spec for spec in registry["factors"].values() if spec["source"] == "french"]
    risk_free = registry["factor_data_modes"]["french"]["risk_free"]
    for dataset_key, file_name in registry["french_datasets"].items():
        table = french.get_french_file(file_name, tmp_path)
        needed = {spec["column"] for spec in french_factors if spec["dataset"] == dataset_key}
        if risk_free["dataset"] == dataset_key:
            needed.add(risk_free["column"])
        assert needed <= set(table.columns), f"{file_name} is missing {needed - set(table.columns)}"
        # Sanity: daily market moves are small decimals, not percents.
        assert table.abs().max().max() < 1.0
