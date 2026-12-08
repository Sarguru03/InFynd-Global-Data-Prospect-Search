"""Extract and validate location filters using the supplied global reference data."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
_LOCATION_NAMES: Dict[str, set[str]] = {"state": set(), "city": set()}
for _record in LOCATION_RECORDS:
    if _record.get("state"):
        _STATE_RECORDS[_normalize(_record["state"])].append(_record)
        _LOCATION_NAMES["state"].add(_normalize(_record["state"]))
    if _record.get("city"):
        _CITY_RECORDS[_normalize(_record["city"])].append(_record)
        _LOCATION_NAMES["city"].add(_normalize(_record["city"]))
_NAME_TRIGRAMS: Dict[str, Dict[str, set[str]]] = {"state": defaultdict(set), "city": defaultdict(set)}
_NAME_TRIGRAM_COUNTS: Dict[str, Dict[str, int]] = {"state": {}, "city": {}}
for _kind, _names in _LOCATION_NAMES.items():
    for _name in _names:
        _padded_name = f"  {_name}  "
        _trigrams = {_padded_name[_offset:_offset + 3] for _offset in range(len(_padded_name) - 2)}
        _NAME_TRIGRAM_COUNTS[_kind][_name] = len(_trigrams)
        for _tri in _trigrams:
            _NAME_TRIGRAMS[_kind][_tri].add(_name)

_MAX_COUNTRY_WORDS = max((len(_k.split()) for _k in _COUNTRY_LOOKUP), default=1)
_MAX_STATE_WORDS = max((len(_k.split()) for _k in _STATE_RECORDS), default=1)
_MAX_CITY_WORDS = max((len(_k.split()) for _k in _CITY_RECORDS), default=1)
_MAX_LOCATION_WORDS = max(_MAX_COUNTRY_WORDS, _MAX_STATE_WORDS, _MAX_CITY_WORDS)

# Common English/query words that happen to collide with 2-3 char place names
# (e.g. "as", "bar", "bay", "est", "man", "new", "old") or should be skipped in fuzzy search.
_SINGLE_WORD_STOPWORDS = {
    "all", "and", "any", "are", "around", "as", "at", "bar", "based", "bay",
    "branch", "business", "businesses", "by", "can", "city", "code", "companies",
    "company", "contact", "contacts", "contat", "contats", "country", "do",
    "email", "emailable", "end", "est", "except", "exclude", "find", "firm",
    "firms", "for", "from", "had", "has", "have", "head", "headquartered",
    "headquarters", "hq", "in", "include", "into", "is", "located", "location",
    "locations", "look", "looking", "main", "man", "men", "near", "new", "no",
    "not", "of", "office", "offices", "old", "on", "only", "or", "other", "our",
    "out", "people", "per", "person", "persons", "phone", "phoneable", "postal",
    "postcode", "records", "remove", "search", "set", "show", "single", "site",
    "sites", "state", "states", "that", "the", "their", "them", "there", "these",
    "this", "those", "to", "top", "under", "use", "via", "was", "were", "where",
    "which", "who", "with", "without", "you", "your", "zip",
}
_NON_LOCATION_WORDS = _SINGLE_WORD_STOPWORDS | {
    "britain", "great", "kingdom", "republic", "united",
}
_EXCLUSION_CUE_RE = re.compile(
    r"\b(exclude|excludes|excluded|excluding|except|without|remove|not|unless|outside|apart\s+from|other\s+than)\b"
)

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


def _render_system_prompt(candidates: Optional[List[Dict[str, str]]] = None) -> str:
    template = Template(PROMPT_PATH.read_text(encoding="utf-8"))
    return template.render(location_candidates=json.dumps(candidates or [], ensure_ascii=False))


def _iter_word_spans(words: List[str], max_width: int) -> List[Tuple[int, int, str]]:
    """Generate (start_idx, end_idx, span) tuples ordered longest-span first."""
    n = len(words)
    upper = min(n, max_width)
    spans: List[Tuple[int, int, str]] = []
    for width in range(upper, 0, -1):
        for start in range(n - width + 1):
            spans.append((start, start + width, " ".join(words[start:start + width])))
    return spans


def _exact_country_matches(words: List[str]) -> List[Tuple[int, int, str, str]]:
    """Find exact country/alias matches via word-boundary n-gram dictionary lookups."""
    matches: List[Tuple[int, int, str, str]] = []
    used_tokens: set[int] = set()
    seen_canonical: set[str] = set()
    for start, end, span in _iter_word_spans(words, _MAX_COUNTRY_WORDS):
        if any(idx in used_tokens for idx in range(start, end)):
            continue
        canonical = _COUNTRY_LOOKUP.get(span)
        if canonical and canonical in COUNTRIES:
            used_tokens.update(range(start, end))
            if canonical not in seen_canonical:
                seen_canonical.add(canonical)
                matches.append((start, end, span, canonical))
    return matches


def _location_candidates(
    query: str,
    limit: int = 40,
    track_fuzzy: bool = False,
) -> List[Dict[str, str]] | Tuple[List[Dict[str, str]], bool]:
    """Find a small set of catalog-backed names mentioned or misspelled in the query."""
    normalized_query = _normalize(query)
    words = normalized_query.split()
    candidates: Dict[tuple[str, str], Dict[str, str]] = {}
    used_fuzzy = False

    def add(kind: str, name: str) -> None:
        rows = _STATE_RECORDS.get(name, []) if kind == "state" else _CITY_RECORDS.get(name, [])
        for row in rows:
            item = {"type": kind, "value": row[kind], "country": row["country"], "state": row["state"]}
            candidates[(kind, json.dumps(item, sort_keys=True))] = item

    country_tokens: set[int] = set()
    for start, end, _span, canonical in _exact_country_matches(words):
        country_tokens.update(range(start, end))
        candidates[("country", _normalize(canonical))] = {
            "type": "country", "value": canonical, "country": canonical, "state": "",
        }

    exact_matched_tokens: set[int] = set(country_tokens)
    all_spans = _iter_word_spans(words, max(_MAX_STATE_WORDS, _MAX_CITY_WORDS))

    for kind, names in (("state", _LOCATION_NAMES["state"]), ("city", _LOCATION_NAMES["city"])):
        kind_tokens: set[int] = set()
        for start, end, span in all_spans:
            if len(span) < 3 or (end - start == 1 and span in _SINGLE_WORD_STOPWORDS):
                continue
            if any(idx in country_tokens or idx in kind_tokens for idx in range(start, end)):
                continue
            if span in names:
                add(kind, span)
                kind_tokens.update(range(start, end))
                exact_matched_tokens.update(range(start, end))

    # Run fuzzy trigram matching only on remaining non-stopword spans (1-4 words, len >= 5).
    fuzzy_spans = [
        (start, end, span)
        for start, end, span in all_spans
        if (end - start) <= 4
        and len(span) >= 5
        and not any(idx in exact_matched_tokens for idx in range(start, end))
        and not all(tok in _NON_LOCATION_WORDS for tok in words[start:end])
        and not (end - start > 1 and any(tok in _SINGLE_WORD_STOPWORDS for tok in words[start:end]))
    ]

    for start, end, span in fuzzy_spans:
        padded = f"  {span}  "
        span_trigrams = {padded[offset:offset + 3] for offset in range(len(padded) - 2)}
        span_len = len(span)
        min_overlap = max(2, len(span_trigrams) // 2)
        for kind in ("state", "city"):
            trigram_index = _NAME_TRIGRAMS[kind]
            trigram_counts = _NAME_TRIGRAM_COUNTS[kind]
            overlap_counts: Counter[str] = Counter()
            for tri in span_trigrams:
                for name in trigram_index.get(tri, ()):
                    overlap_counts[name] += 1
            close = []
            for name, overlap in overlap_counts.items():
                if overlap < min_overlap or abs(span_len - len(name)) > 2:
                    continue
                # Quick Dice upper bound before slower SequenceMatcher.
                if (2.0 * overlap) / (len(span_trigrams) + trigram_counts[name]) < 0.45:
                    continue
                ratio = SequenceMatcher(None, span, name).ratio()
                if ratio >= 0.72:
                    close.append((ratio, name))
            if close:
                used_fuzzy = True
            for _, name in sorted(close, reverse=True)[:5]:
                add(kind, name)

    # Put city matches before broad state-name matches so common state names do
    # not crowd the actual requested city out of the compact prompt.
    priority = {"country": 0, "city": 1, "state": 2}
    ordered = sorted(candidates.values(), key=lambda item: priority.get(item["type"], 3))
    # Candidates are only hints for the model; exact data validation still runs later.
    limited = ordered[:limit]
    return (limited, used_fuzzy) if track_fuzzy else limited


def _keep_catalog_candidates(payload: Any, candidates: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """Discard model-produced countries, states, or cities that were not retrieved from the catalog."""
    allowed: Dict[tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for candidate in candidates:
        allowed[(candidate["type"], _normalize(candidate["value"]))].append(candidate)
    retained = []
    for item in _normalise_items(payload):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type", "")).strip().lower()
        if kind in {"postcode", "location_type"}:
            retained.append(item)
            continue
        matches = allowed.get((kind, _normalize(str(item.get("value", "")))), [])
        if not matches:
            continue
        country = str(item.get("country_context", "")).strip()
        state = str(item.get("state_context", "")).strip()
        if country:
            matches = [candidate for candidate in matches if _normalize(country) == _normalize(candidate["country"])]
        if state:
            matches = [candidate for candidate in matches if _normalize(state) == _normalize(candidate["state"])]
        if not matches:
            continue
        # Preserve ambiguity if the prompt did not give enough context to choose
        # among same-named places; _build_filters will then report it.
        candidate = matches[0] if len(matches) == 1 else None
        # Canonicalize hierarchy from the selected catalog record, never from model inference.
        item["value"] = matches[0]["value"]
        if candidate and kind in {"city", "state"}:
            item["country_context"] = candidate["country"]
            item["state_context"] = candidate["state"] if kind == "city" else ""
        retained.append(item)
    return retained


def _merge_fallback_items(
    extracted: List[Dict[str, Any]], fallback: List[Dict[str, str]]
) -> List[Dict[str, Any]]:
    """Use deterministic matches to fill gaps without adding a second scope for the same place."""
    extracted_locations = {
        (str(item.get("type", "")).strip().lower(), _normalize(str(item.get("value", ""))))
        for item in extracted
        if isinstance(item, dict)
    }
    return extracted + [
        item for item in fallback
        if (item.get("type", "").strip().lower(), _normalize(item.get("value", ""))) not in extracted_locations
    ]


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
                if fmt == "include":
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
            if fmt == "include":
                _add_value(filters, FIELD_BY_SCOPE[scope]["country"], fmt, value=parent_country)
                _add_value(filters, FIELD_BY_SCOPE[scope]["state"], fmt, value=parent_state)
            _add_value(filters, column, fmt, value=city)
        elif city_locations:
            # A shared city name can refer to several catalog locations. On include,
            # return every matching parent; on exclude, exclude only the city itself
            # so parent countries and states are not wiped out.
            if fmt == "include":
                for parent_country in sorted({location[0] for location in city_locations}):
                    _add_value(filters, FIELD_BY_SCOPE[scope]["country"], fmt, value=parent_country)
                for parent_state in sorted({location[1] for location in city_locations}):
                    _add_value(filters, FIELD_BY_SCOPE[scope]["state"], fmt, value=parent_state)
            for matched_city in sorted({location[2] for location in city_locations}):
                _add_value(filters, column, fmt, value=matched_city)
        else:
            _add_value(filters, column, fmt, reason=f"'{source_text}' is not present in the supported location reference data")

    return list(filters.values())


def _fallback_location_items(query: str) -> List[Dict[str, str]]:
    """Resolve unambiguous reference-data locations via O(1) query n-gram lookups."""
    normalized_query = _normalize(query)
    words = normalized_query.split()
    scope = "hq" if re.search(r"\b(headquartered|headquarters|hq)\b", normalized_query) else (
        "contact" if re.search(r"\b(contact|contacts|contat|contats|people|person|persons)\b", normalized_query) else "office"
    )
    fmt = "exclude" if _EXCLUSION_CUE_RE.search(normalized_query) else "include"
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
    used_tokens: set[int] = set()
    for start, end, span, canonical in _exact_country_matches(words):
        used_tokens.update(range(start, end))
        items.append({"type": "country", "value": canonical, "source_text": span,
                      "country_context": "", "state_context": "", "scope": scope, "format": fmt})

    query_country = next((row["value"] for row in items if row["type"] == "country"), None)
    # A UK postcode is a strong country cue and disambiguates city names such
    # as Bristol when the user doesn't repeat the country.
    if postcode_match and re.match(r"^[A-Z]{1,2}\d", postcode_match.group(1), re.IGNORECASE):
        uk = _COUNTRY_LOOKUP.get("united kingdom")
        if uk:
            query_country = query_country or uk

    mentioned_states: List[str] = []
    seen_states: set[str] = set()
    state_spans = _iter_word_spans(words, _MAX_STATE_WORDS)
    for start, end, span in state_spans:
        if len(span) < 3 or (end - start == 1 and span in _SINGLE_WORD_STOPWORDS):
            continue
        if any(idx in used_tokens for idx in range(start, end)):
            continue
        rows = _STATE_RECORDS.get(span)
        if not rows:
            continue
        # If no country was specified and the same name is also a city (e.g. "Manchester"),
        # avoid hijacking the city with an unexpected state-only match like Manchester, Jamaica.
        if not query_country and span in _CITY_RECORDS:
            continue
        canonical = rows[0]["state"]
        matches = _matching_records("state", canonical, country=query_country)
        if len({(r["country"], r["state"]) for r in matches}) == 1:
            used_tokens.update(range(start, end))
            if canonical not in seen_states:
                seen_states.add(canonical)
                mentioned_states.append(canonical)
                items.append({"type": "state", "value": canonical, "source_text": canonical,
                              "country_context": query_country or matches[0]["country"], "state_context": "",
                              "scope": scope, "format": fmt})
    query_state = mentioned_states[0] if len(mentioned_states) == 1 else None

    seen_cities: set[Tuple[str, str, str]] = set()
    city_spans = _iter_word_spans(words, _MAX_CITY_WORDS)
    for start, end, span in city_spans:
        if len(span) < 3 or (end - start == 1 and span in _SINGLE_WORD_STOPWORDS):
            continue
        if any(idx in used_tokens for idx in range(start, end)):
            continue
        rows = _CITY_RECORDS.get(span)
        if not rows:
            continue
        candidates = [
            r for r in rows
            if (not query_country or r["country"] == query_country)
            and (not query_state or r["state"] == query_state)
        ]
        locations = {(r["country"], r["state"], r["city"]) for r in candidates}
        if len(locations) == 1:
            used_tokens.update(range(start, end))
            country, state, city = next(iter(locations))
            if (country, state, city) not in seen_cities:
                seen_cities.add((country, state, city))
                items.append({"type": "city", "value": city, "source_text": city,
                              "country_context": country, "state_context": state,
                              "scope": scope, "format": fmt})
        elif locations:
            # The city name is still usable as a city-only filter. Leave
            # parents empty when the catalog contains multiple places with
            # that name instead of reporting an ambiguity as an error.
            used_tokens.update(range(start, end))
            city = sorted(locations)[0][2]
            if ("", "", city) not in seen_cities:
                seen_cities.add(("", "", city))
                items.append({"type": "city", "value": city, "source_text": city,
                              "country_context": "", "state_context": "",
                              "scope": scope, "format": fmt})

    if postcode_match:
        items.append({"type": "postcode", "value": postcode_match.group(1), "source_text": postcode_match.group(1),
                      "country_context": "", "state_context": "", "scope": "office", "format": fmt})
    seen_location_types: set[str] = set()
    for phrase, canonical in sorted(LOCATION_TYPE_LOOKUP.items(), key=lambda kv: len(kv[0]), reverse=True):
        if canonical not in seen_location_types and re.search(rf"\b{re.escape(phrase)}\b", normalized_query):
            seen_location_types.add(canonical)
            items.append({"type": "location_type", "value": canonical, "source_text": phrase,
                          "country_context": "", "state_context": "", "scope": "office", "format": fmt})
    return items


def _can_use_deterministic_fast_path(
    query: str,
    deterministic: List[Dict[str, str]],
    used_fuzzy: bool,
) -> bool:
    """Return True when deterministic lookup resolves the query cleanly without needing an LLM."""
    if not deterministic or used_fuzzy:
        return False

    normalized = _normalize(query)
    # Multi-polarity / negation / exception phrasing needs LLM scope & polarity parsing.
    if _EXCLUSION_CUE_RE.search(normalized):
        return False

    # Mixed scopes in one query (e.g. "headquartered in X and branch in Y") need the LLM.
    has_hq = bool(re.search(r"\b(headquartered|headquarters|hq)\b", normalized))
    has_contact = bool(re.search(r"\b(contact|contacts|contat|contats|people|person|persons)\b", normalized))
    has_office = bool(re.search(r"\b(office|offices|branch|single\s+site|single\s+location|head\s+office)\b", normalized))
    if sum((has_hq, has_contact, has_office)) > 1:
        return False

    # If any city/state match remains ambiguous (missing parent context), let the LLM verify.
    for item in deterministic:
        kind = item.get("type")
        if kind == "city" and (not item.get("country_context") or not item.get("state_context")):
            return False
        if kind == "state" and not item.get("country_context"):
            return False

    return True


def _prepare_location_inputs(query: str) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], bool]:
    """Run CPU-bound candidate & deterministic resolution off the event loop."""
    candidates, used_fuzzy = _location_candidates(query, track_fuzzy=True)
    deterministic = _fallback_location_items(query)
    fast_path = _can_use_deterministic_fast_path(query, deterministic, used_fuzzy)
    return candidates, deterministic, fast_path


async def extract_location_filters(query: str) -> List[Dict[str, Any]]:
    """Extract location filters and normalize country, state, and city names."""
    query = (query or "").strip()
    if not query:
        return []

    candidates, deterministic, fast_path = await asyncio.to_thread(_prepare_location_inputs, query)
    if fast_path:
        return _build_filters(query, deterministic)

    try:
        payload = await _get_client().complete_json(
            prompt=query,
            system_prompt=_render_system_prompt(candidates),
            observation_name="extract_location",
        )
        extracted = _keep_catalog_candidates(payload, candidates)
        if extracted:
            if _EXCLUSION_CUE_RE.search(_normalize(query)):
                return _build_filters(query, extracted)
            return _build_filters(query, _merge_fallback_items(extracted, deterministic))
        return _build_filters(query, deterministic)
    except Exception:
        logger.exception("Location extraction failed")
        return _build_filters(query, deterministic)
