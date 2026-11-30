"""Read holdings from a broker screenshot or PDF statement with the Claude API (vision).

One request to Claude Opus 5.5 with a strict JSON output format returns each line: name, a best-guess
Yahoo ticker, quantity and/or market value, currency and a confidence flag, plus the account total
shown. The rows then go into the manual-holdings editor for REVIEW: nothing is analyzed until the
user checks and saves them.

The image or PDF is sent to Anthropic for processing. The API key comes from .env
(ANTHROPIC_API_KEY) or the environment and is never printed.
"""

import base64
import json
from dataclasses import dataclass, field
from typing import Callable, Literal

import pandas as pd
from pydantic import BaseModel

from src.config import load_env

MODEL = "claude-opus-5-5"
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}
PDF_TYPE = "application/pdf"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PDF_BYTES = 30 * 1024 * 1024
TOTAL_TOLERANCE = 0.02  # rows within 2% of the stated total = nothing obviously misread


class ExtractedRow(BaseModel):
    name: str
    ticker: str
    is_cash: bool
    quantity: float | None
    market_value: float | None
    currency: str
    confidence: Literal["high", "medium", "low"]


class Extraction(BaseModel):
    holdings: list[ExtractedRow]
    total_value: float | None
    total_currency: str
    notes: str


NULLABLE_NUMBER = {"anyOf": [{"type": "number"}, {"type": "null"}]}
SCHEMA = {
    "type": "object",
    "properties": {
        "holdings": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "ticker": {"type": "string"},
                "is_cash": {"type": "boolean"},
                "quantity": NULLABLE_NUMBER,
                "market_value": NULLABLE_NUMBER,
                "currency": {"type": "string"},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            },
            "required": ["name", "ticker", "is_cash", "quantity", "market_value", "currency", "confidence"],
            "additionalProperties": False,
        }},
        "total_value": NULLABLE_NUMBER,
        "total_currency": {"type": "string"},
        "notes": {"type": "string"},
    },
    "required": ["holdings", "total_value", "total_currency", "notes"],
    "additionalProperties": False,
}

INSTRUCTIONS = """This is a screenshot or statement of a brokerage account. Extract every holding it shows.

For each line:
- name: the security name as shown.
- ticker: the Yahoo Finance ticker. US listings have no suffix (AAPL, BRK-B: share classes use a dash).
  Other exchanges take Yahoo's suffix: Toronto .TO, TSX Venture .V, London .L, Tokyo .T, Hong Kong .HK,
  Xetra .DE, Paris .PA, Amsterdam .AS, Stockholm .ST, Swiss .SW, Australia .AX. Use the exchange or
  currency shown to choose (a CAD price usually means Toronto). Use "CASH" for cash balances.
- is_cash: true for cash and money-market balances.
- quantity: number of shares/units if shown, else null. Negative for short positions.
- market_value: the position's market value if shown (negative for shorts), else null.
- currency: the ISO code of the currency that line is shown in (USD, CAD, ...).
- confidence: "low" if the ticker is a guess or a number was hard to read.

Also give total_value and total_currency for the account total if one is shown (else null and ""), and
anything a reviewer should know in notes. Copy numbers exactly; never invent rows or values that aren't visible."""


@dataclass
class ImportResult:
    rows: pd.DataFrame                     # ticker, amount, currency: ready for the holdings editor (values)
    extraction: Extraction
    warnings: list[str] = field(default_factory=list)


def _content_block(data: bytes, media_type: str) -> dict:
    encoded = base64.standard_b64encode(data).decode("utf-8")
    if media_type == PDF_TYPE:
        if len(data) > MAX_PDF_BYTES:
            raise ValueError("That PDF is too large (over 30 MB). Upload only the holdings pages.")
        return {"type": "document", "source": {"type": "base64", "media_type": PDF_TYPE, "data": encoded}}
    if media_type not in IMAGE_TYPES:
        raise ValueError("Upload a PNG, JPEG, WebP or GIF screenshot, or a PDF statement.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("That image is over 5 MB. Crop it to the holdings table or save it as a JPEG.")
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": encoded}}


def make_client():
    """Anthropic client: ANTHROPIC_API_KEY from .env if set, else the SDK's own credential lookup."""
    import anthropic
    key = load_env().get("ANTHROPIC_API_KEY")
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


def extract(data: bytes, media_type: str, client=None) -> Extraction:
    """Ask Claude to read the holdings in an image or PDF. Raises ValueError with a readable reason."""
    import anthropic
    block = _content_block(data, media_type)
    client = client or make_client()
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if this model declines, Anthropic re-runs the request on a fallback model
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": [block, {"type": "text", "text": INSTRUCTIONS}]}],
        )
    except anthropic.AuthenticationError:
        raise ValueError("No valid Anthropic API key: add ANTHROPIC_API_KEY=... to .env (see README).") from None
    except anthropic.RateLimitError:
        raise ValueError("The Anthropic API is rate-limiting requests; try again in a minute.") from None
    except anthropic.APIStatusError as error:
        raise ValueError(f"The Anthropic API returned an error ({error.status_code}).") from None
    except anthropic.APIConnectionError:
        raise ValueError("Couldn't reach the Anthropic API (network problem).") from None
    except TypeError as error:  # e.g. no credentials configured at all
        raise ValueError(f"The Anthropic client isn't set up: {error}") from None

    if response.stop_reason == "refusal":
        raise ValueError("The model declined to read this file.")
    if response.stop_reason == "max_tokens":
        raise ValueError("The statement is too long to read in one go; upload fewer pages.")
    text = next((b.text for b in response.content if b.type == "text"), "")
    return Extraction.model_validate(json.loads(text))


def to_editor_rows(extraction: Extraction, quote: Callable[[str], tuple[str, float]],
                   units_per_usd: Callable[[str], float]) -> ImportResult:
    """Turn extracted lines into editor rows (dollar values, each row in its own currency) + warnings.

    A line with only a quantity is valued at the latest price. Rows are checked against the account
    total shown, when there is one.
    """
    rows, warnings = [], []
    for line in extraction.holdings:
        ticker = "CASH" if line.is_cash else line.ticker.strip().upper()
        currency = line.currency.strip().upper()
        amount = line.market_value
        if amount is None and line.quantity is not None and not line.is_cash:
            try:
                listing, price = quote(ticker)
                amount, currency = line.quantity * price, listing
                warnings.append(f"{ticker}: no market value shown; valued {line.quantity:g} shares at today's price.")
            except ValueError:
                pass
        if amount is None:
            warnings.append(f"{line.name}: no value or quantity could be read; left out.")
            continue
        if not ticker:
            warnings.append(f"{line.name}: no ticker; add it before saving.")
        if line.confidence == "low":
            warnings.append(f"{line.name} ({ticker or '?'}): low confidence; check the ticker and amount.")
        rows.append({"ticker": ticker, "amount": float(amount), "currency": currency})

    frame = pd.DataFrame(rows, columns=["ticker", "amount", "currency"])
    if extraction.total_value and extraction.total_currency and len(frame):
        total_currency = extraction.total_currency.strip().upper()
        try:
            summed = sum(amount * units_per_usd(total_currency) / units_per_usd(currency or total_currency)
                         for amount, currency in zip(frame["amount"], frame["currency"]))
            gap = summed / extraction.total_value - 1
            if abs(gap) > TOTAL_TOLERANCE:
                warnings.insert(0, f"The rows add up to {summed:,.0f} {total_currency}, but the account total shown "
                                   f"is {extraction.total_value:,.0f} ({gap:+.1%}). A row may be misread or missing.")
        except Exception:
            warnings.append("Couldn't compare the rows with the account total (unknown currency).")
    if extraction.notes:
        warnings.append(f"Note from the reader: {extraction.notes}")
    return ImportResult(frame, extraction, warnings)
