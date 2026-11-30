"""Smoke test: the dashboard renders every tab without errors (needs cached data: `network`)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.network

APP = str(Path(__file__).resolve().parent.parent / "src" / "app.py")


@pytest.fixture(autouse=True)
def private_snapshot_file(tmp_path, monkeypatch):
    # The dashboard auto-saves a daily snapshot; keep test runs out of the real history.
    monkeypatch.setenv("RISK_TRACKER_SNAPSHOTS", str(tmp_path / "snapshots.parquet"))


def run_app():
    app = AppTest.from_file(APP, default_timeout=180)
    app.run()
    return app


def assert_rendered(app):
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert [tab.label for tab in app.tabs] == ["Overview", "Factor regression", "Attribution", "Correlations",
                                               "Risk", "Drift"]
    assert len(app.dataframe) >= 8  # ... + risk table view + stress summary
    stress = next(df for df in app.dataframe if "Factor-implied (CAD)" in df.value.columns)
    assert "COVID crash" in stress.value.index


def test_correlation_tab_residual_view_and_circular_flag():
    app = run_app()
    correlation_radio = next(r for r in app.radio if r.label == "Correlation of")
    correlation_radio.set_value("Residual returns (after factors)")
    app.run()
    assert_rendered(app)
    assert any("XLU" in info.value and "circular" in info.value for info in app.info)


def test_dashboard_renders_with_defaults_and_saves_one_snapshot(tmp_path):
    from src.data.snapshots import load_snapshots
    app = run_app()
    assert_rendered(app)
    assert any("Factor data runs through" in info.value for info in app.info)
    saved = load_snapshots()
    assert not saved.empty and saved["as_of"].nunique() == 1
    app.run()  # opening again the same day doesn't add another
    assert len(load_snapshots()) == len(saved)


def test_dashboard_renders_in_hybrid_mode():
    app = run_app()
    sidebar_radio(app, "Factor data").set_value("hybrid")
    app.run()
    assert_rendered(app)
    assert any("estimated from ETF proxies" in warning.value for warning in app.warning)
    from src.data.snapshots import load_snapshots
    assert load_snapshots().empty or set(load_snapshots()["mode"]) == {"french"}  # non-default: not saved


def sidebar_radio(app, label):
    return next(radio for radio in app.sidebar.radio if radio.label == label)


def test_dashboard_renders_in_etf_mode_weekly_with_ridge():
    app = run_app()
    sidebar_radio(app, "Factor data").set_value("etf")
    sidebar_radio(app, "Return frequency").set_value("weekly")
    app.sidebar.toggle[0].set_value(True)        # ridge
    app.run()
    assert_rendered(app)
    assert any("CMA" in info.value for info in app.info)  # dropped factors are announced


def test_flex_source_with_options_renders_and_reconciles(monkeypatch):
    # The made-up Flex statement (fake account): stocks, a TSX name, a short, an AAPL call, cash.
    from src.data import flex
    sample = (Path(__file__).parent / "fixtures" / "flex_sample.xml").read_bytes()
    monkeypatch.setattr(flex, "get_statement", lambda refresh=False: sample)
    app = run_app()
    sidebar_radio(app, "Positions").set_value("flex")
    app.run()
    assert_rendered(app)
    options_table = next(df for df in app.dataframe if "delta_source" in df.value.columns)
    assert len(options_table.value) == 1
    assert any("IBKR reports a NAV" in text.value for text in list(app.caption) + list(app.warning))


def test_manual_entry_without_holdings_asks_for_them():
    app = run_app()
    sidebar_radio(app, "Positions").set_value("holdings")
    app.run()
    assert not app.exception
    assert any("Check & save" in info.value for info in app.info)


def test_manual_entry_with_saved_weights_runs_the_analysis():
    import pandas as pd
    from src.data.holdings import Holdings, save_holdings
    save_holdings(Holdings("weights", "listing", 100_000, pd.DataFrame(
        [("AAPL", 40, ""), ("SHOP.TO", 25, ""), ("XOM", 20, "")], columns=["ticker", "amount", "currency"])))
    app = run_app()
    sidebar_radio(app, "Positions").set_value("holdings")
    app.run()
    assert_rendered(app)
    holdings_table = next(df for df in app.dataframe if "status" in df.value.columns)
    assert {"AAPL", "SHOP.TO", "XOM", "CASH_CAD"} <= set(holdings_table.value.index)  # 15% remainder = cash

    next(button for button in app.button if button.label == "Check & save").click()
    app.run()
    assert any("Saved 3 holdings" in message.value and "+15.0% left as cash" in message.value
               for message in app.success)


def test_model_preset_resets_academic_factors():
    app = run_app()
    app.sidebar.selectbox(key="model").set_value("CAPM")
    app.run()
    assert_rendered(app)
    assert app.session_state["factor_MKT"] is True
    assert app.session_state["factor_SMB"] is False
    assert app.session_state["factor_XLK"] is True  # not preset-controlled: keeps its own flag
