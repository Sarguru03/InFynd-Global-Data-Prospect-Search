"""LLM-only industry and sector classification against project reference data."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Template

from src.utils import LLMClient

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
        _client = LLMClient(observation_name="global_classify_industry")
    return _client


def _empty_result() -> Dict[str, Dict[str, List[str]]]:
    return {
        "company_sector": {"include": [], "exclude": []},
        "company_industry": {"include": [], "exclude": []},
        "industry_keyword": {"include": [], "exclude": []},
    }


def _query_contains(query: str, span: str) -> bool:
    def normalize(value: str) -> str:
        return " ".join("".join(char if char.isascii() and char.isalnum() else " " for char in value.casefold()).split())

    normalized_span = normalize(span)
    return bool(normalized_span) and f" {normalized_span} " in f" {normalize(query)} "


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

        if kind == "keyword" and _query_contains(query, source_text):
            _append_unique(
                result,
                "industry_keyword",
                fmt,
                source_text,
            )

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
            observation_name="global_classify_industry",
        )
        return _build_result(query, payload)
    except Exception:
        logger.exception("Industry classification failed")
        return _empty_result()
