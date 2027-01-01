"""Anthropic (Claude) vision access for the circuit tutor.

All three perception stages - full-image inspection, zoom re-inspection and
graph extraction - go through `ask_vision_json`, which uses the Messages API
with structured outputs so the model is constrained to return JSON matching a
schema we supply. `ask_text` is used for the final student-facing explanation.
"""

import base64
import io
import json
import os

from anthropic import Anthropic
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-6")
MAX_TOKENS = int(os.getenv("ANTHROPIC_MAX_TOKENS", "16000"))
# Thinking is always on for this model family; `effort` is how we control depth.
EFFORT = os.getenv("ANTHROPIC_EFFORT", "medium")

# Per-million-token prices for the configured model, so a run can report what
# it actually cost. Override in .env if you switch models.
PRICE_IN = float(os.getenv("ANTHROPIC_PRICE_IN", "4.00"))
PRICE_OUT = float(os.getenv("ANTHROPIC_PRICE_OUT", "20.00"))

_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}
_budget_usd = None


class BudgetExceeded(RuntimeError):
    """Raised instead of making a call that would take spending past the cap."""


def set_budget(usd: float | None) -> None:
    """Refuse to make further calls once `usd` has been spent. None disables."""
    global _budget_usd
    _budget_usd = usd


def get_usage() -> dict:
    return dict(_usage)


def reset_usage() -> None:
    _usage.update(calls=0, input_tokens=0, output_tokens=0, usd=0.0)


def _check_budget() -> None:
    if _budget_usd is not None and _usage["usd"] >= _budget_usd:
        raise BudgetExceeded(
            f"Budget of ${_budget_usd:.2f} reached - spent ${_usage['usd']:.4f} "
            f"over {_usage['calls']} calls. Stopped before the next call."
        )


def _record(response) -> None:
    """Accumulate billed tokens. Thinking tokens are billed as output."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    inp = getattr(usage, "input_tokens", 0) or 0
    out = getattr(usage, "output_tokens", 0) or 0
    _usage["calls"] += 1
    _usage["input_tokens"] += inp
    _usage["output_tokens"] += out
    _usage["usd"] += inp / 1e6 * PRICE_IN + out / 1e6 * PRICE_OUT


SYSTEM_PROMPT = (
    "You are a careful circuit-diagram analysis assistant. Never invent"
    " connections that are not visible. Where the evidence is insufficient,"
    " say so explicitly using the uncertainty fields provided, rather than"
    " guessing."
)


def _client() -> Anthropic:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is missing. Add it to your .env file or environment."
        )
    return Anthropic()


def image_to_block(image: Image.Image) -> dict:
    """Encode a PIL image as an Anthropic base64 image content block."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    encoded = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": encoded,
        },
    }


def ask_vision_json(image: Image.Image, prompt: str, schema: dict) -> dict:
    """Send an image plus a prompt and get back JSON validated against `schema`.

    Structured outputs constrain decoding, so the response is a JSON object of
    the shape we asked for - there is no prose to strip and no regex parsing.
    """
    client = _client()

    def call():
        _check_budget()
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            output_config={
                "effort": EFFORT,
                "format": {"type": "json_schema", "schema": schema},
            },
            messages=[
                {
                    "role": "user",
                    "content": [image_to_block(image), {"type": "text", "text": prompt}],
                }
            ],
        )
        # Record before any error handling: a retried call is still billed.
        _record(response)
        return response

    response = call()
    # Schema enforcement can fail on a first attempt; resending often succeeds.
    if response.stop_reason == "schema_enforcement_failed":
        response = call()

    if response.stop_reason != "end_turn":
        raise RuntimeError(
            f"Model did not return usable JSON (stop_reason={response.stop_reason})."
        )

    text = next(
        (b.text for b in reversed(response.content) if b.type == "text"), ""
    )
    return json.loads(text)


def ask_text(prompt: str, system: str, effort: str = "low") -> str:
    """Plain text completion, used for the student-facing explanation."""
    client = _client()
    _check_budget()
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system,
        output_config={"effort": effort},
        messages=[{"role": "user", "content": prompt}],
    )
    _record(response)
    if response.stop_reason == "refusal":
        return "An explanation could not be generated for this circuit."
    return next(
        (b.text for b in response.content if b.type == "text"),
        "An explanation could not be generated.",
    )
