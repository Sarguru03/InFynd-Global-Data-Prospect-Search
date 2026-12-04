"""Classify intent signals against the configured dropdown category/topic/value catalog."""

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
CONFIG_PATH = MODULE_DIR / "config" / "dropdown_signals_cleaned.json"
PROMPT_PATH = MODULE_DIR / "prompts" / "signals_classifier.jinja2"

with CONFIG_PATH.open(encoding="utf-8") as handle:
    SIGNAL_CATALOG = json.load(handle)

CATEGORIES = {row["category"] for row in SIGNAL_CATALOG}
TOPIC_CATEGORIES = {row["topic"]: row["category"] for row in SIGNAL_CATALOG}
_SIGNAL_TERMS = {
    str(term)
    for row in SIGNAL_CATALOG
    for term in (row["category"], row["topic"], *row.get("values", []))
    if len(str(term).strip()) >= 4
}
_GENERIC_SINGLE_TERM_CUES = {
    "analytics", "cloud", "data", "finance", "management", "marketing", "operations",
    "other", "platform", "public", "sales", "security", "services", "software", "strategy",
}
_SIGNAL_TERMS = {
    term for term in _SIGNAL_TERMS
    if len(re.findall(r"[A-Za-z0-9]+", term)) > 1 or term.casefold() not in _GENERIC_SINGLE_TERM_CUES
}
_SIGNAL_TERM_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(
        re.escape(term) for term in sorted(_SIGNAL_TERMS, key=len, reverse=True)
    ) + r")(?![a-z0-9])",
    re.IGNORECASE,
)
_SIGNAL_ABBREVIATION_PATTERN = re.compile(
    r"\b(?:ai|ml|llm|slm|rag|mlops|nlp|nlu|xai|tts|ocr|mcp|crm|saas|paas)\b",
    re.IGNORECASE,
)
_SIGNAL_INTENT_PATTERN = re.compile(
    r"\b(?:signals?|intent|topics?|trends?|buying interest|purchase intent|market interest|"
    r"interested in|interest in|researching|research intent|tracking demand|demand for|"
    r"adoption signals?)\b",
    re.IGNORECASE,
)
_client: LLMClient | None = None


def query_mentions_signal_catalog(query: str) -> bool:
    """Return whether a query mentions a configured category, topic, or value."""
    return bool(_SIGNAL_TERM_PATTERN.search(query or "") or _SIGNAL_ABBREVIATION_PATTERN.search(query or ""))


def query_requests_signal_filter(query: str) -> bool:
    """Require explicit intent/signal context to disambiguate from industry searches."""
    return bool(_SIGNAL_INTENT_PATTERN.search(query or ""))


def _get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient(observation_name="intent_signal_classification")
    return _client


def _empty_filters() -> dict[str, dict[str, list[str]]]:
    return {
        "intent_category": {"include": [], "exclude": []},
        "intent_topic": {"include": [], "exclude": []},
    }


def _render_prompt() -> str:
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"))
    compact_catalog = [
        {"category": row["category"], "topic": row["topic"], "values": row.get("values", [])}
        for row in SIGNAL_CATALOG
    ]
    return template.render(signal_catalog=json.dumps(compact_catalog, ensure_ascii=False))


def _build_filters(payload: Any) -> dict[str, dict[str, list[str]]]:
    filters = _empty_filters()
    matches = payload.get("matches", []) if isinstance(payload, dict) else payload
    if not isinstance(matches, list):
        return filters

    for match in matches:
        if not isinstance(match, dict):
            continue
        category = str(match.get("category", "")).strip()
        topic = str(match.get("topic") or "").strip()
        matched_type = str(match.get("matched_type", "")).strip().lower()
        value_format = str(match.get("format", "include")).strip().lower()
        if value_format not in {"include", "exclude"}:
            value_format = "include"

        if category not in CATEGORIES:
            continue

        # A direct category request intentionally does not select its topics.
        if matched_type == "category" or not topic:
            if category not in filters["intent_category"][value_format]:
                filters["intent_category"][value_format].append(category)
            continue

        # Only accept catalog topics paired with their configured parent category.
        if TOPIC_CATEGORIES.get(topic) != category:
            continue
        if category not in filters["intent_category"][value_format]:
            filters["intent_category"][value_format].append(category)
        if topic not in filters["intent_topic"][value_format]:
            filters["intent_topic"][value_format].append(topic)

    for column in filters.values():
        column["include"] = [value for value in column["include"] if value not in column["exclude"]]
    return filters


async def classify_intent_signals(query: str) -> dict[str, dict[str, list[str]]]:
    """Extract category-only and category/topic signal selections from a user query."""
    query = (query or "").strip()
    if not query:
        return _empty_filters()
    try:
        payload = await _get_client().complete_json(
            prompt=query,
            system_prompt=_render_prompt(),
            observation_name="intent_signal_classification",
        )
        return _build_filters(payload)
    except Exception:
        logger.exception("Intent signal classification failed")
        return _empty_filters()
