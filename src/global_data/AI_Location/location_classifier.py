"""Extract and validate location filters using the supplied global reference data."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from jinja2 import Template

from src.utils.llm import LLMClient

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).resolve().parent
DATA_PATH = MODULE_DIR / "Config" / "country_state_city.json"
PROMPT_PATH = MODULE_DIR / "prompts" / "location_classifier.jinja2"


def _normalize(value: str) -> str:
    folded = unicodedata.normalize("NFKD", value.casefold())
    unaccented = "".join(char for char in folded if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", unaccented).strip()


def _load_locations() -> tuple[List[Dict[str, str]], List[str]]:
    with DATA_PATH.open(encoding="utf-8") as handle:
        records = json.load(handle)
    countries = sorted({row["country"] for row in records if row.get("country")})
    return records, countries


LOCATION_RECORDS, COUNTRIES = _load_locations()
COUNTRY_ALIASES = {
    "uk": "United Kingdom",
    "u k": "United Kingdom",
    "great britain": "United Kingdom",
    "britain": "United Kingdom",
    "u s": "United States",
    "us": "United States",
    "usa": "United States",
    "u s a": "United States",
    "united states of america": "United States",
    "uae": "United Arab Emirates",
}
_COUNTRY_LOOKUP = {_normalize(value): value for value in COUNTRIES}
_COUNTRY_LOOKUP.update(
    {_normalize(alias): canonical for alias, canonical in COUNTRY_ALIASES.items() if canonical in COUNTRIES}
)
_STATE_RECORDS: Dict[str, List[Dict[str, str]]] = defaultdict(list)
_CITY_RECORDS: Dict[str, List[Dict[str, str]]] = defaultdict(list)
for _record in LOCATION_RECORDS:
    if _record.get("state"):
        _STATE_RECORDS[_normalize(_record["state"])].append(_record)
    if _record.get("city"):
        _CITY_RECORDS[_normalize(_record["city"])].append(_record)
_client: Optional[LLMClient] = None

FIELD_BY_SCOPE = {
    "office": {
        "country": "office_country",
        "state": "office_state",
        "city": "office_city",
        "postcode": "office_postcode",
    },
    "contact": {
        "country": "contact_country",
        "state": "contact_state",
        "city": "contact_city",
    },
    "hq": {
        "country": "hq_country",
        "state": "hq_state",
        "city": "hq_city",
    },
}
LOCATION_TYPE_LOOKUP = {
    "single site": "Single Site",
    "single location": "Single Site",
    "branch": "Branch",
    "branch office": "Branch",
    "head office": "Head Office",
    "headquarters": "Head Office",
    "head quarter": "Head Office",
    "hq": "Head Office",
    "main office": "Head Office",
}


def _get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient(observation_name="extract_location")
    return _client


def _render_system_prompt() -> str:
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"))
    return template.render(countries=json.dumps(COUNTRIES, ensure_ascii=False))


def _source_is_in_query(query: str, source_text: str) -> bool:
    return bool(source_text.strip()) and _normalize(source_text) in _normalize(query)


def _matching_records(
    entity_type: str,
    value: str,
    country: Optional[str] = None,
    state: Optional[str] = None,
) -> List[Dict[str, str]]:
    normalized = _normalize(value)
    index = _STATE_RECORDS if entity_type == "state" else _CITY_RECORDS
    return [
        row for row in index.get(normalized, [])
        if (country is None or row["country"] == country)
        and (state is None or row["state"] == state)
    ]


def _empty_filter(column: str) -> Dict[str, Any]:
    return {"column_name": column, "inclusion": [], "exclusion": [], "reasoning": []}


def _add_value(
    filters: Dict[str, Dict[str, Any]],
    column: str,
    fmt: str,
    value: Optional[str] = None,
    reason: Optional[str] = None,
) -> None:
    item = filters.setdefault(column, _empty_filter(column))
    target = "inclusion" if fmt == "include" else "exclusion"
    if value and value not in item[target]:
        item[target].append(value)
    if reason and reason not in item["reasoning"]:
        item["reasoning"].append(reason)


def _normalise_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("locations", payload.get("items", []))
    return payload if isinstance(payload, list) else []


def _build_filters(query: str, payload: Any) -> List[Dict[str, Any]]:
    items = [item for item in _normalise_items(payload) if isinstance(item, dict)]
    filters: Dict[str, Dict[str, Any]] = {}

    valid_items: List[Dict[str, str]] = []
    for item in items:
        entity_type = str(item.get("type", "")).strip().lower()
        source_text = str(item.get("source_text", item.get("value", ""))).strip()
        value = str(item.get("value", "")).strip()
        scope = str(item.get("scope", "office")).strip().lower()
        fmt = str(item.get("format", "include")).strip().lower()
        if scope not in FIELD_BY_SCOPE:
            scope = "office"
        if fmt not in {"include", "exclude"}:
            fmt = "include"
        if entity_type not in {"country", "state", "city", "postcode", "location_type"}:
            continue
        if not _source_is_in_query(query, source_text):
            continue
        valid_items.append({
            "type": entity_type,
            "source_text": source_text,
            "value": value,
            "scope": scope,
            "format": fmt,
            "country": str(item.get("country_context", "")).strip(),
            "state": str(item.get("state_context", "")).strip(),
        })

    for item in valid_items:
        entity_type = item["type"]
        scope = item["scope"]
        fmt = item["format"]
        source_text = item["source_text"]
        value = item["value"]

        if entity_type == "location_type":
            column = "office_location_type"
            resolved = LOCATION_TYPE_LOOKUP.get(_normalize(value))
            if resolved:
                _add_value(filters, column, fmt, value=resolved)
            else:
                _add_value(filters, column, fmt, reason=f"'{source_text}' is not a supported company location type")
            continue

        column = FIELD_BY_SCOPE.get(scope, {}).get(entity_type)
        if not column:
            continue

        country_text = item["country"]
        state_text = item["state"]
        country = _COUNTRY_LOOKUP.get(_normalize(country_text)) if country_text else None
        if country_text and not country:
            _add_value(filters, column, fmt, reason=f"'{country_text}' is not present in the supported location reference data")
            continue

        if entity_type == "country":
            resolved_country = _COUNTRY_LOOKUP.get(_normalize(value))
            if resolved_country:
                _add_value(filters, column, fmt, value=resolved_country)
            else:
                _add_value(filters, column, fmt, reason=f"'{source_text}' is not present in the supported location reference data")
            continue

        if entity_type == "postcode":
            _add_value(filters, column, fmt, value=value or source_text)
            continue

        state = None
        if state_text:
            state_rows = _matching_records("state", state_text, country=country)
            state_names = {row["state"] for row in state_rows}
            state = next(iter(state_names)) if len(state_names) == 1 else None
            if not state:
                _add_value(filters, column, fmt, reason=f"'{state_text}' is not a valid state for the requested country")
                continue

        if entity_type == "state":
            matches = _matching_records("state", value, country=country)
            state_names = {row["state"] for row in matches}
            countries = {row["country"] for row in matches}
            if len(state_names) == 1 and len(countries) == 1:
                parent_country = next(iter(countries))
                _add_value(filters, FIELD_BY_SCOPE[scope]["country"], fmt, value=parent_country)
                _add_value(filters, column, fmt, value=next(iter(state_names)))
            elif state_names:
                _add_value(filters, column, fmt, value=sorted(state_names)[0])
                _add_value(filters, column, fmt, reason=f"'{source_text}' occurs in more than one country; specify the country to disambiguate it")
            else:
                _add_value(filters, column, fmt, reason=f"'{source_text}' is not present in the supported location reference data")
            continue

        city_matches = _matching_records("city", value, country=country, state=state)
        city_locations = {(row["country"], row["state"], row["city"]) for row in city_matches}
        if len(city_locations) == 1:
            parent_country, parent_state, city = next(iter(city_locations))
            _add_value(filters, FIELD_BY_SCOPE[scope]["country"], fmt, value=parent_country)
            _add_value(filters, FIELD_BY_SCOPE[scope]["state"], fmt, value=parent_state)
            _add_value(filters, column, fmt, value=city)
        elif city_locations:
            _add_value(filters, column, fmt, reason=f"'{source_text}' occurs in more than one state or country; specify the state or country to disambiguate it")
        else:
            _add_value(filters, column, fmt, reason=f"'{source_text}' is not present in the supported location reference data")

    return list(filters.values())


def _fallback_location_items(query: str) -> List[Dict[str, str]]:
    """Resolve unambiguous reference-data locations if the model returns none."""
    normalized_query = _normalize(query)
    scope = "hq" if re.search(r"\b(headquartered|headquarters|hq)\b", normalized_query) else (
        "contact" if re.search(r"\b(contact|contacts|people|person|persons)\b", normalized_query) else "office"
    )
    fmt = "exclude" if re.search(r"\b(exclude|except|without|remove|not)\b", normalized_query) else "include"
    items: List[Dict[str, str]] = []
    postcode_match = re.search(
        r"\b(?:postcode|postal\s+code|zip\s+code)\s*[:#]?\s*([A-Z0-9]{2,4}\s?[A-Z0-9]{2,4})\b",
        query,
        re.IGNORECASE,
    )
    if not postcode_match:
        postcode_match = re.search(r"\b([A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2})\b", query, re.IGNORECASE)

    # Extract canonical countries and states mentioned explicitly. City matches
    # below use these as context to disambiguate duplicate place names.
    for canonical in COUNTRIES:
        if _normalize(canonical) in normalized_query:
            items.append({"type": "country", "value": canonical, "source_text": canonical,
                          "country_context": "", "state_context": "", "scope": scope, "format": fmt})
    for alias, canonical in COUNTRY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", normalized_query) and canonical in COUNTRIES:
            items.append({"type": "country", "value": canonical, "source_text": alias,
                          "country_context": "", "state_context": "", "scope": scope, "format": fmt})

    query_country = next((row["value"] for row in items if row["type"] == "country"), None)
    # A UK postcode is a strong country cue and disambiguates city names such
    # as Bristol when the user doesn't repeat the country.
    if postcode_match and re.match(r"^[A-Z]{1,2}\d", postcode_match.group(1), re.IGNORECASE):
        uk = _COUNTRY_LOOKUP.get("united kingdom")
        if uk:
            query_country = query_country or uk
    mentioned_states: List[str] = []
    for normalized_name, rows in _STATE_RECORDS.items():
        canonical = rows[0]["state"]
        if normalized_name and re.search(rf"\b{re.escape(normalized_name)}\b", normalized_query):
            matches = _matching_records("state", canonical, country=query_country)
            if len({(r["country"], r["state"]) for r in matches}) == 1:
                mentioned_states.append(canonical)
                items.append({"type": "state", "value": canonical, "source_text": canonical,
                              "country_context": query_country or matches[0]["country"], "state_context": "",
                              "scope": scope, "format": fmt})
    query_state = mentioned_states[0] if len(mentioned_states) == 1 else None

    for normalized_name, rows in _CITY_RECORDS.items():
        if normalized_name and re.search(rf"\b{re.escape(normalized_name)}\b", normalized_query):
            candidates = [r for r in rows if (not query_country or r["country"] == query_country)
                          and (not query_state or r["state"] == query_state)]
            locations = {(r["country"], r["state"], r["city"]) for r in candidates}
            if len(locations) == 1:
                country, state, city = next(iter(locations))
                items.append({"type": "city", "value": city, "source_text": city,
                              "country_context": country, "state_context": state,
                              "scope": scope, "format": fmt})

    if postcode_match:
        items.append({"type": "postcode", "value": postcode_match.group(1), "source_text": postcode_match.group(1),
                      "country_context": "", "state_context": "", "scope": "office", "format": fmt})
    for phrase, canonical in LOCATION_TYPE_LOOKUP.items():
        if re.search(rf"\b{re.escape(phrase)}\b", normalized_query):
            items.append({"type": "location_type", "value": canonical, "source_text": phrase,
                          "country_context": "", "state_context": "", "scope": "office", "format": fmt})
    return items


async def extract_location_filters(query: str) -> List[Dict[str, Any]]:
    """Extract location filters and normalize country, state, and city names."""
    query = (query or "").strip()
    if not query:
        return []

    try:
        payload = await _get_client().complete_json(
            prompt=query,
            system_prompt=_render_system_prompt(),
            observation_name="extract_location",
        )
        extracted = _normalise_items(payload)
        deterministic = _fallback_location_items(query)
        return _build_filters(query, extracted + deterministic)
    except Exception:
        logger.exception("Location extraction failed")
        return _build_filters(query, _fallback_location_items(query))
