"""The read-only JSON API."""

import pytest
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_settings_come_from_the_registry():
    body = client.get("/settings").json()
    assert body["default_model"] == "FF7"
    assert set(body["factor_data_modes"]) == {"french", "etf", "hybrid"}
    assert "MKT" in body["factors"]


def test_bad_setting_is_a_400_not_a_crash():
    response = client.get("/analysis", params={"model": "NOPE"})
    assert response.status_code == 400 and "model" in response.json()["detail"]


def test_api_is_read_only():
    # Only GET routes exist (plus FastAPI's own docs routes).
    for route in app.routes:
        assert getattr(route, "methods", {"GET"}) <= {"GET", "HEAD"}, route.path


@pytest.mark.network
def test_analysis_and_friends_return_json():
    analysis = client.get("/analysis").json()
    assert analysis["settings"]["model"] == "FF7"
    assert "MKT" in analysis["exposures"]
    assert analysis["holdings"]["columns"][:2] == ["symbol", "currency"]
    assert analysis["portfolio_regression"]["n_obs"] > 100

    weekly_etf = client.get("/analysis", params={"factor_data": "etf", "frequency": "weekly"}).json()
    assert "CMA" in weekly_etf["dropped_factors"]

    assert client.get("/risk").json()["effective_bets"]["by_weight"] > 1
    assert {s["key"] for s in client.get("/stress").json()} >= {"covid_2020"}
    assert client.get("/correlations", params={"kind": "residual"}).json()["kind"] == "residual"
    assert client.get("/rolling", params={"holding": "AAPL"}).json()["holding"] == "AAPL"
    assert client.get("/rolling", params={"holding": "NOPE"}).status_code == 404
