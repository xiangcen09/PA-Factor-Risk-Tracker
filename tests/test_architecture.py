"""Hard rules from CLAUDE.md that can be checked mechanically."""

import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
ENGINE_FILES = sorted((SRC / "data").glob("*.py")) + sorted((SRC / "models").glob("*.py"))
STREAMLIT_IMPORT = re.compile(r"^\s*(import streamlit|from streamlit)", re.MULTILINE)


@pytest.mark.parametrize("path", ENGINE_FILES, ids=lambda path: f"{path.parent.name}/{path.name}")
def test_engine_never_imports_streamlit(path):
    # The engine must stay UI-independent so the dashboard can later become a website.
    assert not STREAMLIT_IMPORT.search(path.read_text(encoding="utf-8"))


ALL_SOURCE = sorted(SRC.rglob("*.py"))
ORDER_CALL = re.compile(r"(place|modify|cancel|create|submit)_?orders?\b|placeOrder|cancelOrder", re.IGNORECASE)


@pytest.mark.parametrize("path", ALL_SOURCE, ids=lambda path: str(path.relative_to(SRC)))
def test_nothing_can_touch_orders(path):
    # Hard rule: read-only. No code may place, modify or cancel orders.
    assert not ORDER_CALL.search(path.read_text(encoding="utf-8"))
