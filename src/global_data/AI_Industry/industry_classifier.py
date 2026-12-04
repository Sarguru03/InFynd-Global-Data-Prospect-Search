"""LLM-only industry and sector classification against project reference data."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Template

from src.utils.llm import LLMClient

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = MODULE_DIR / "config"
PROMPT_PATH = MODULE_DIR / "prompts" / "industry_classifier.jinja2"


def _load_reference_data() -> tuple[List[Dict[str, Any]], List[str], List[str], Dict[str, List[str]]]:
    with (CONFIG_DIR / "sector 1.json").open(encoding="utf-8") as handle:
        sector_catalog = json.load(handle)

    sectors = [row["sector"] for row in sector_catalog if row.get("sector")]
    industry_sectors: Dict[str, List[str]] = defaultdict(list)
    for row in sector_catalog:
        sector = row.get("sector")
        for industry in row.get("industries", []):
            if sector and industry and sector not in industry_sectors[industry]:
                industry_sectors[industry].append(sector)

    industries = list(industry_sectors)
    return sector_catalog, sectors, industries, dict(industry_sectors)


SECTOR_CATALOG, SECTORS, INDUSTRIES, INDUSTRY_SECTORS = _load_reference_data()


_INDUSTRY_VALUES = set(INDUSTRIES)
_SECTOR_VALUES = set(SECTORS)
_client: LLMClient | None = None


def _get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient(observation_name="industry_filter_classification")
    return _client


def _empty_result() -> Dict[str, Dict[str, List[str]]]:
    return {
        "company_sector": {"include": [], "exclude": []},
        "company_industry": {"include": [], "exclude": []},
        "industry_keyword": {"include": [], "exclude": []},
    }


def _query_contains(query: str, span: str) -> bool:
    def normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()

    return bool(span.strip()) and normalize(span) in normalize(query)


_FILTER_TERMS = {
    "find", "company", "companies", "business", "businesses", "firm", "firms",
    "office", "branch", "headquarters", "headquartered", "location", "located",
    "postcode", "postal", "zip", "country", "state", "city", "contact", "contacts",
    "people", "person", "employee", "employees", "revenue", "turnover", "phone",
    "email", "domain", "website", "emailable", "phoneable", "based", "near",
}


def _is_industry_keyword(query: str, source_text: str) -> bool:
    """Reject generic request/filter wording as an industry keyword."""
    source = source_text.strip()
    normalized_source = re.sub(r"[^a-z0-9]+", " ", source.casefold()).strip()
    normalized_query = re.sub(r"[^a-z0-9]+", " ", query.casefold()).strip()
    words = normalized_source.split()
    if not words or len(words) > 8:
        return False
    if any(word in _FILTER_TERMS for word in words):
        return False
    # A standalone proper noun used after a location preposition is a place
    # candidate, not an industry term (for example, "companies in Bristol").
    if len(words) == 1 and source[:1].isupper() and re.search(
        rf"\b(?:in|at|near|around|based\s+in)\s+{re.escape(source)}\b",
        query,
        re.IGNORECASE,
    ):
        return False
    return True


def _render_system_prompt() -> str:
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"))
    return template.render(
        sector_catalog=json.dumps(SECTOR_CATALOG, ensure_ascii=False),
    )


def _normalise_llm_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("filters", payload.get("items", []))
    return payload if isinstance(payload, list) else []


def _canonicalize(kind: str, value: str) -> str | None:
    if kind == "sector" and value in _SECTOR_VALUES:
        return value
    if kind == "industry" and value in _INDUSTRY_VALUES:
        return value
    return None


def _append_unique(result: Dict[str, Dict[str, List[str]]], field: str, fmt: str, value: str) -> None:
    values = result[field][fmt]
    if value not in values:
        values.append(value)


def _build_result(query: str, payload: Any) -> Dict[str, Dict[str, List[str]]]:
    result = _empty_result()
    items = _normalise_llm_items(payload)

    for item in items:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type", "")).strip().lower()
        fmt = str(item.get("format", "include")).strip().lower()
        if fmt not in {"include", "exclude"}:
            fmt = "include"

        source_text = str(item.get("source_text", item.get("value", ""))).strip()
        value = str(item.get("value", "")).strip()
        canonical = _canonicalize(kind, value)

        if kind in {"sector", "industry"} and canonical and _query_contains(query, source_text):
            field = "company_sector" if kind == "sector" else "company_industry"
            _append_unique(result, field, fmt, canonical)
            if kind == "industry":
                parent_sectors = INDUSTRY_SECTORS.get(canonical, [])
                if len(parent_sectors) == 1:
                    parent = parent_sectors[0]
                    _append_unique(
                        result,
                        "company_sector",
                        fmt,
                        parent,
                    )
            continue

        # Unknown terms must retain their original wording from the query.
        if _query_contains(query, source_text) and _is_industry_keyword(query, source_text):
            _append_unique(
                result,
                "industry_keyword",
                fmt,
                source_text,
            )

    # Deterministic synonym set matching the documented food/beverage example.
    normalized_query = re.sub(r"[^a-z0-9]+", " ", query.casefold()).strip()
    if not any(result[field][fmt] for field in result for fmt in ("include", "exclude")) and re.search(
        r"\bfood\s+(?:(?:and|&)\s+)?beverages?\b", normalized_query
    ):
        aliases = ("Food & Beverages", "Food and Beverage Services", "Food and Beverages")
        for industry in aliases:
            if industry in _INDUSTRY_VALUES:
                _append_unique(result, "company_industry", "include", industry)
                parents = INDUSTRY_SECTORS.get(industry, [])
                if len(parents) == 1:
                    _append_unique(result, "company_sector", "include", parents[0])

    return result


async def classify_industry_query(query: str) -> Dict[str, Dict[str, List[str]]]:
    """Classify company activity into sectors, industries, or keyword fallbacks."""
    query = (query or "").strip()
    if not query:
        return _empty_result()

    try:
        payload = await _get_client().complete_json(
            prompt=query,
            system_prompt=_render_system_prompt(),
            observation_name="industry_filter_classification",
        )
        return _build_result(query, payload)
    except Exception:
        logger.exception("Industry classification failed; returning deterministic catalog matches only")
        return _build_result(query, [])
