"""Screenshot import with a fake Claude client: no real API calls, no cost."""

import json
from types import SimpleNamespace

import pytest

from src.data import screenshot
from src.data.screenshot import Extraction, extract, to_editor_rows

QUOTES = {"AAPL": ("USD", 200.0), "SHOP.TO": ("CAD", 100.0)}
UNITS_PER_USD = {"USD": 1.0, "CAD": 1.4}


def quote(ticker):
    if ticker not in QUOTES:
        raise ValueError("unknown")
    return QUOTES[ticker]


def reply(payload: dict, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason,
                           content=[SimpleNamespace(type="text", text=json.dumps(payload))])


class FakeClient:
    """Records the request and returns a canned structured answer."""

    def __init__(self, response):
        self.response, self.request = response, None
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.request = request
        return self.response


ANSWER = {
    "holdings": [
        {"name": "Apple Inc", "ticker": "aapl", "is_cash": False, "quantity": 50, "market_value": 10_000,
         "currency": "USD", "confidence": "high"},
        {"name": "Shopify", "ticker": "SHOP.TO", "is_cash": False, "quantity": 30, "market_value": None,
         "currency": "CAD", "confidence": "medium"},
        {"name": "Cash", "ticker": "", "is_cash": True, "quantity": None, "market_value": 1_400,
         "currency": "CAD", "confidence": "high"},
    ],
    "total_value": 18_400, "total_currency": "CAD", "notes": "",
}
PNG = b"\x89PNG fake image bytes"


def test_request_uses_strict_json_output_fallbacks_and_the_image():
    client = FakeClient(reply(ANSWER))
    extract(PNG, "image/png", client=client)
    request = client.request
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert request["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in request["betas"]
    image = request["messages"][0]["content"][0]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png"


def test_extracted_rows_become_editor_values_and_match_the_total():
    result = to_editor_rows(extract(PNG, "image/png", client=FakeClient(reply(ANSWER))), quote, UNITS_PER_USD.get)
    rows = result.rows.set_index("ticker")
    assert rows.loc["AAPL", "amount"] == 10_000 and rows.loc["AAPL", "currency"] == "USD"
    assert rows.loc["SHOP.TO", "amount"] == 3_000          # quantity only: 30 x C$100
    assert rows.loc["CASH", "amount"] == 1_400
    # 10,000 USD = 14,000 CAD; + 3,000 + 1,400 = 18,400 CAD = the total shown -> no mismatch warning
    assert not any("account total" in w for w in result.warnings)
    assert any("SHOP.TO" in w and "today's price" in w for w in result.warnings)


def test_a_misread_row_is_caught_by_the_total_check():
    misread = json.loads(json.dumps(ANSWER))
    misread["holdings"][0]["market_value"] = 1_000            # 10,000 read as 1,000
    result = to_editor_rows(Extraction.model_validate(misread), quote, UNITS_PER_USD.get)
    assert "account total" in result.warnings[0]


def test_low_confidence_and_missing_ticker_are_flagged():
    shaky = {"holdings": [{"name": "Mystery Fund", "ticker": "", "is_cash": False, "quantity": None,
                           "market_value": 500, "currency": "USD", "confidence": "low"}],
             "total_value": None, "total_currency": "", "notes": "Blurry"}
    result = to_editor_rows(Extraction.model_validate(shaky), quote, UNITS_PER_USD.get)
    assert any("no ticker" in w for w in result.warnings)
    assert any("low confidence" in w for w in result.warnings)
    assert any("Blurry" in w for w in result.warnings)


def test_refusal_is_a_readable_error():
    with pytest.raises(ValueError, match="declined"):
        extract(PNG, "image/png", client=FakeClient(reply(ANSWER, stop_reason="refusal")))


def test_unsupported_and_oversized_files_are_rejected_before_any_request():
    with pytest.raises(ValueError, match="PNG"):
        extract(b"x", "text/plain", client=FakeClient(reply(ANSWER)))
    with pytest.raises(ValueError, match="5 MB"):
        extract(b"x" * (screenshot.MAX_IMAGE_BYTES + 1), "image/png", client=FakeClient(reply(ANSWER)))


def test_pdf_is_sent_as_a_document():
    client = FakeClient(reply(ANSWER))
    extract(b"%PDF-1.7 fake", "application/pdf", client=client)
    assert client.request["messages"][0]["content"][0]["type"] == "document"
