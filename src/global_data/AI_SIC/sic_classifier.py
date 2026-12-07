"""Extract SIC codes from user requests using the supplied SIC reference catalog."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from jinja2 import Template

from src.utils.llm import LLMClient

logger = logging.getLogger(__name__)
MODULE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = MODULE_DIR / "Config" / "sic_codes.json"
PROMPT_PATH = MODULE_DIR / "prompts" / "sic_code_classifier.jinja2"

with CONFIG_PATH.open(encoding="utf-8") as handle:
    _catalog_data = json.load(handle)
SIC_CATALOG = _catalog_data.get("sic_codes", [])
SIC_CODES = {str(row["sic_code"]): row["sic_text"] for row in SIC_CATALOG}
_client: LLMClient | None = None


def _get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient(observation_name="sic_code_classification")
    return _client


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def _render_prompt() -> str:
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"))
    return template.render(sic_catalog=json.dumps(SIC_CATALOG, ensure_ascii=False))


def _extract_matches(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("matches", [])
    return [item for item in payload if isinstance(item, dict)] if isinstance(payload, list) else []


def _build_filter(query: str, payload: Any) -> list[dict[str, Any]]:
    include: list[str] = []
    exclude: list[str] = []
    normalized_query = _normalize(query)

    for item in _extract_matches(payload):
        code = str(item.get("sic_code", "")).strip()
        source_text = str(item.get("source_text", "")).strip()
        description = str(item.get("sic_text", "")).strip()
        match_format = str(item.get("format", "include")).strip().lower()
        if (
            code not in SIC_CODES
            or _normalize(description) != _normalize(SIC_CODES[code])
            or not source_text
            or _normalize(source_text) not in normalized_query
        ):
            continue
        target = exclude if match_format == "exclude" else include
        if code not in target:
            target.append(code)

    # Preserve directly supplied catalog codes even if the model omits them,
    # but only when the request explicitly identifies the numbers as SIC codes.
    if re.search(r"\bsic\b|standard\s+industrial\s+classification", query, re.IGNORECASE):
        for found in re.finditer(r"(?<!\d)(\d{4,5})(?!\d)", query):
            code = found.group(1)
            if code not in SIC_CODES:
                continue
            prefix = query[max(0, found.start() - 50):found.start()]
            negated = re.search(r"\b(?:exclude|except|without|remove|not)\b[^,;.!?]*$", prefix, re.IGNORECASE)
            target = exclude if negated else include
            if code not in target:
                target.append(code)

    include = [code for code in include if code not in exclude]
    if not include and not exclude:
        return []
    return [{
        "column_name": "company_sic_code",
        "inclusion": include,
        "exclusion": exclude,
        "reasoning": [],
    }]


async def classify_sic_codes(query: str) -> list[dict[str, Any]]:
    """Return validated SIC code filters requested by the user."""
    query = (query or "").strip()
    if not query:
        return []
    try:
        payload = await _get_client().complete_json(
            prompt=query,
            system_prompt=_render_prompt(),
            observation_name="sic_code_classification",
        )
    except Exception:
        logger.exception("SIC code extraction failed; retaining only explicit catalog codes")
        payload = []
    return _build_filter(query, payload)
