"""Extract location filters with the LLM and validate them against the catalog.

Exact and fuzzy catalog candidates provide spelling hints to the model. Only
locations selected by the model become filters, with catalog-derived parents.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from jinja2 import Template

from src.utils import LLMClient

__all__ = ["extract_location_filters"]

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).resolve().parent
DATA_PATH = MODULE_DIR / "Config" / "country_state_city.json"
COUNTY_DATA_PATH = MODULE_DIR / "Config" / "uk_counties.json"
PROMPT_PATH = MODULE_DIR / "prompts" / "location_classifier.jinja2"

# A location item as produced by the LLM.
LocationItem = Dict[str, Any]
# A catalog candidate: {"type", "value", "country", "state"}.
Candidate = Dict[str, str]
# A filter block: {"column_name", "inclusion", "exclusion", "reasoning"}.
LocationFilter = Dict[str, Any]
# (start_word_index, end_word_index, normalized_span)
WordSpan = Tuple[int, int, str]

# --- Tunables -----------------------------------------------------------------

# Upper bound for the LLM call.
LLM_TIMEOUT_SECONDS = float(os.getenv("LOCATION_LLM_TIMEOUT_SECONDS", "30"))
# Maximum catalog candidates passed to the LLM prompt.
MAX_PROMPT_CANDIDATES = 40
# Fuzzy matching: spans of at most this many words and at least this many chars.
FUZZY_MAX_SPAN_WORDS = 4
FUZZY_MIN_SPAN_CHARS = 5
# Fuzzy matching: maximum length difference between span and catalog name.
FUZZY_MAX_LENGTH_DIFF = 2
# Fuzzy matching: cheap trigram Dice pre-filter, then SequenceMatcher ratio.
FUZZY_MIN_DICE = 0.45
FUZZY_MIN_RATIO = 0.72
# Fuzzy matching: best matches kept per span and entity type.
FUZZY_MAX_MATCHES = 5
# Exact matching ignores spans shorter than this.
MIN_EXACT_SPAN_CHARS = 3

# --- Vocabulary -----------------------------------------------------------------

INCLUDE = "include"
EXCLUDE = "exclude"
SCOPE_OFFICE = "office"
SCOPE_HQ = "hq"
SCOPE_CONTACT = "contact"
ENTITY_TYPES = frozenset({"country", "state", "county", "city", "postcode", "location_type"})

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

CITY_RENAMES = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}

FIELD_BY_SCOPE = {
    SCOPE_OFFICE: {
        "country": "office_country",
        "state": "office_state",
        "county": "office_county",
        "city": "office_city",
        "postcode": "office_postcode",
    },
    SCOPE_CONTACT: {
        "country": "contact_country",
        "state": "contact_state",
        "county": "contact_county",
        "city": "contact_city",
    },
    SCOPE_HQ: {
        "country": "hq_country",
        "state": "hq_state",
        "county": "hq_county",
        "city": "hq_city",
    },
}
LOCATION_TYPE_COLUMN = "office_location_type"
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
# Longest phrase first so "branch office" wins over "branch".
_SINGLE_WORD_STOPWORDS = frozenset({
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
})
_NON_LOCATION_WORDS = _SINGLE_WORD_STOPWORDS | {"britain", "great", "kingdom", "republic", "united"}

# --- Text helpers ---------------------------------------------------------------

@lru_cache(maxsize=65536)
def _normalize(value: str) -> str:
    """Casefold, strip accents, and collapse non-alphanumerics to single spaces."""
    folded = unicodedata.normalize("NFKD", value.casefold())
    unaccented = "".join(char for char in folded if not unicodedata.combining(char))
    return " ".join("".join(char if char.isascii() and char.isalnum() else " " for char in unaccented).split())


def _trigrams(text: str) -> Set[str]:
    padded = f"  {text}  "
    return {padded[offset:offset + 3] for offset in range(len(padded) - 2)}


def _iter_word_spans(words: List[str], max_width: int) -> List[WordSpan]:
    """All contiguous word spans up to max_width words, longest first."""
    n = len(words)
    spans: List[WordSpan] = []
    for width in range(min(n, max_width), 0, -1):
        for start in range(n - width + 1):
            spans.append((start, start + width, " ".join(words[start:start + width])))
    return spans


def _overlaps(start: int, end: int, used: Set[int]) -> bool:
    return any(idx in used for idx in range(start, end))


def _is_exact_match_noise(start: int, end: int, span: str) -> bool:
    """Spans too short, or single stopwords, are never exact location matches."""
    return len(span) < MIN_EXACT_SPAN_CHARS or (end - start == 1 and span in _SINGLE_WORD_STOPWORDS)


def _clean(value: Any) -> str:
    return str(value if value is not None else "").strip()


# --- Reference data -------------------------------------------------------------

@dataclass(frozen=True)
class _LocationIndex:
    """Lookup structures built once from the reference data."""

    countries: frozenset
    country_lookup: Dict[str, str]           # normalized name/alias -> canonical country
    counties: Dict[str, str]                 # normalized UK county -> canonical county label
    states: Dict[str, List[Dict[str, str]]]  # normalized state -> catalog rows
    cities: Dict[str, List[Dict[str, str]]]  # normalized city -> catalog rows
    trigrams: Dict[str, Dict[str, Set[str]]]  # kind -> trigram -> normalized names
    trigram_counts: Dict[str, Dict[str, int]]  # kind -> normalized name -> trigram count
    max_country_words: int
    max_state_words: int
    max_county_words: int
    max_city_words: int

    def records(self, kind: str) -> Dict[str, List[Dict[str, str]]]:
        if kind == "state":
            return self.states
        if kind == "county":
            return {name: [{"county": county, "country": "United Kingdom", "state": ""}]
                    for name, county in self.counties.items()}
        return self.cities


def _build_location_index(path: Path = DATA_PATH) -> _LocationIndex:
    started = time.perf_counter()
    try:
        with path.open(encoding="utf-8") as handle:
            records = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot load location reference data from {path}: {exc}") from exc
    if not isinstance(records, list):
        raise RuntimeError(f"Location reference data in {path} must be a JSON list")

    countries = frozenset(row["country"] for row in records if row.get("country"))
    country_lookup = {_normalize(country): country for country in countries}
    country_lookup.update(
        {_normalize(alias): canonical for alias, canonical in COUNTRY_ALIASES.items() if canonical in countries}
    )

    try:
        with COUNTY_DATA_PATH.open(encoding="utf-8") as handle:
            county_labels = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot load UK county labels from {COUNTY_DATA_PATH}: {exc}") from exc
    if not isinstance(county_labels, list) or any(not isinstance(label, str) for label in county_labels):
        raise RuntimeError(f"UK county labels in {COUNTY_DATA_PATH} must be a JSON list of strings")
    counties = {_normalize(label): label.strip() for label in county_labels if label.strip()}

    states: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    cities: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    seen_states: Set[Tuple[str, str]] = set()
    for row in records:
        if row.get("state"):
            state_key = (row["country"], row["state"])
            if state_key not in seen_states:
                seen_states.add(state_key)
                states[_normalize(row["state"])].append(row)
        if row.get("city"):
            cities[_normalize(row["city"])].append(row)

    trigrams: Dict[str, Dict[str, Set[str]]] = {
        "state": defaultdict(set), "county": defaultdict(set), "city": defaultdict(set),
    }
    trigram_counts: Dict[str, Dict[str, int]] = {"state": {}, "county": {}, "city": {}}
    for kind, names in (("state", states.keys()), ("county", counties.keys()), ("city", cities.keys())):
        for name in names:
            name_trigrams = _trigrams(name)
            trigram_counts[kind][name] = len(name_trigrams)
            for tri in name_trigrams:
                trigrams[kind][tri].add(name)

    def max_words(keys: Iterable[str]) -> int:
        return max((len(key.split()) for key in keys), default=1)

    index = _LocationIndex(
        countries=countries,
        country_lookup=country_lookup,
        counties=counties,
        states=dict(states),
        cities=dict(cities),
        trigrams={kind: dict(table) for kind, table in trigrams.items()},
        trigram_counts=trigram_counts,
        max_country_words=max_words(country_lookup),
        max_state_words=max_words(states),
        max_county_words=max_words(counties),
        max_city_words=max_words(cities),
    )
    logger.info(
        "Loaded location data: %d rows, %d countries, %d states, %d UK counties, %d cities in %.2fs",
        len(records), len(countries), len(states), len(counties), len(cities), time.perf_counter() - started,
    )
    return index


# Built at import so the first request does not pay the load cost; a missing or
# corrupt data file fails application startup instead of individual requests.
_INDEX = _build_location_index()


def _resolve_country(text: str) -> Optional[str]:
    return _INDEX.country_lookup.get(_normalize(text)) if text else None


def _matching_records(
    entity_type: str,
    value: str,
    country: Optional[str] = None,
    state: Optional[str] = None,
) -> List[Dict[str, str]]:
    return [
        row for row in _INDEX.records(entity_type).get(_normalize(value), [])
        if (country is None or row["country"] == country)
        and (state is None or row["state"] == state)
    ]


# --- Candidate retrieval (LLM hints) --------------------------------------------

def _exact_country_matches(words: List[str]) -> List[Tuple[int, int, str, str]]:
    """Exact country/alias matches as (start, end, span, canonical), one per country."""
    matches: List[Tuple[int, int, str, str]] = []
    used_tokens: Set[int] = set()
    seen: Set[str] = set()
    state_spans = [
        (start, end, {row["country"] for row in _INDEX.states[name]})
        for start, end, name in _iter_word_spans(words, _INDEX.max_state_words)
        if end - start > 1 and name in _INDEX.states
    ]
    for start, end, span in _iter_word_spans(words, _INDEX.max_country_words):
        if _overlaps(start, end, used_tokens):
            continue
        canonical = _INDEX.country_lookup.get(span)
        if canonical and not any(
            state_start <= start and end <= state_end and state_end - state_start > end - start
            and canonical in state_countries
            for state_start, state_end, state_countries in state_spans
        ):
            used_tokens.update(range(start, end))
            if canonical not in seen:
                seen.add(canonical)
                matches.append((start, end, span, canonical))
    return matches


def _fuzzy_names(kind: str, span: str) -> List[str]:
    """Catalog names of the given kind that closely resemble span, best first."""
    span_trigrams = _trigrams(span)
    min_overlap = max(2, len(span_trigrams) // 2)
    trigram_index = _INDEX.trigrams[kind]
    trigram_counts = _INDEX.trigram_counts[kind]

    overlap_counts: Counter[str] = Counter()
    for tri in span_trigrams:
        for name in trigram_index.get(tri, ()):
            overlap_counts[name] += 1

    close: List[Tuple[float, str]] = []
    for name, overlap in overlap_counts.items():
        if overlap < min_overlap or abs(len(span) - len(name)) > FUZZY_MAX_LENGTH_DIFF:
            continue
        # Cheap Dice upper bound before the slower SequenceMatcher.
        if (2.0 * overlap) / (len(span_trigrams) + trigram_counts[name]) < FUZZY_MIN_DICE:
            continue
        ratio = SequenceMatcher(None, span, name).ratio()
        if ratio >= FUZZY_MIN_RATIO:
            close.append((ratio, name))
    return [name for _, name in sorted(close, reverse=True)[:FUZZY_MAX_MATCHES]]


def _location_candidates(query: str, limit: int = MAX_PROMPT_CANDIDATES) -> List[Candidate]:
    """Catalog-backed names mentioned or misspelled in the query.

    Candidates are hints for the model only; every value is validated against
    the catalog again afterwards.
    """
    words = _normalize(query).split()
    candidates: Dict[Tuple[str, str], Candidate] = {}

    def add(kind: str, name: str) -> None:
        for row in _INDEX.records(kind).get(name, []):
            item = {"type": kind, "value": row[kind], "country": row["country"], "state": row["state"]}
            candidates[(kind, json.dumps(item, sort_keys=True))] = item

    country_tokens: Set[int] = set()
    explicit_countries: Set[str] = set()
    for start, end, _span, canonical in _exact_country_matches(words):
        country_tokens.update(range(start, end))
        explicit_countries.add(canonical)
        candidates[("country", _normalize(canonical))] = {
            "type": "country", "value": canonical, "country": canonical, "state": "",
        }

    exact_matched_tokens: Set[int] = set(country_tokens)
    all_spans = _iter_word_spans(
        words, max(_INDEX.max_state_words, _INDEX.max_county_words, _INDEX.max_city_words)
    )
    possible_city_spans = [
        (start, end, span)
        for start, end, span in all_spans
        if span in _INDEX.cities
        and not _is_exact_match_noise(start, end, span)
        and not _overlaps(start, end, country_tokens)
        and (
            not explicit_countries
            or any(row["country"] in explicit_countries for row in _INDEX.cities[span])
        )
    ]

    for kind in ("county", "state", "city"):
        names = _INDEX.records(kind)
        kind_tokens: Set[int] = set()
        for start, end, span in all_spans:
            if _is_exact_match_noise(start, end, span):
                continue
            if kind == "county" and explicit_countries and "United Kingdom" not in explicit_countries:
                continue
            if kind == "county" and any(
                city_start <= start and end <= city_end and city_end - city_start > end - start
                for city_start, city_end, _city_span in possible_city_spans
            ):
                continue
            if _overlaps(start, end, country_tokens) or _overlaps(start, end, kind_tokens):
                continue
            if span in names:
                add(kind, span)
                kind_tokens.update(range(start, end))
                exact_matched_tokens.update(range(start, end))

    # Fuzzy-match only the remaining spans that could plausibly be a misspelt place.
    fuzzy_spans = [
        span
        for start, end, span in all_spans
        if (end - start) <= FUZZY_MAX_SPAN_WORDS
        and len(span) >= FUZZY_MIN_SPAN_CHARS
        and not _overlaps(start, end, exact_matched_tokens)
        and not all(tok in _NON_LOCATION_WORDS for tok in words[start:end])
        and not (end - start > 1 and any(tok in _SINGLE_WORD_STOPWORDS for tok in words[start:end]))
    ]
    for span in fuzzy_spans:
        for kind in ("county", "state", "city"):
            for name in _fuzzy_names(kind, span):
                add(kind, name)

    # Cities before broad state names so common state names do not crowd the
    # requested city out of the compact prompt.
    priority = {"country": 0, "city": 1, "county": 2, "state": 3}
    ordered = sorted(candidates.values(), key=lambda item: priority.get(item["type"], 3))
    return ordered[:limit]


# --- LLM output validation ------------------------------------------------------

def _normalise_items(payload: Any) -> List[LocationItem]:
    """Accept a list, or a dict wrapping it under "locations"/"items"."""
    if isinstance(payload, dict):
        payload = payload.get("locations", payload.get("items", []))
    return [item for item in payload if isinstance(item, dict)] if isinstance(payload, list) else []


def _closest_country(value: str) -> Optional[str]:
    """Canonical country for a name, alias, or close misspelling of one."""
    exact = _resolve_country(value)
    if exact:
        return exact
    normalized = _normalize(value)
    if len(normalized) < FUZZY_MIN_SPAN_CHARS:
        return None  # too short to correct safely ("us", "uk" are exact aliases)
    best_ratio, best = 0.0, None
    for name, canonical in _INDEX.country_lookup.items():
        if abs(len(name) - len(normalized)) > FUZZY_MAX_LENGTH_DIFF:
            continue
        ratio = SequenceMatcher(None, normalized, name).ratio()
        if ratio > best_ratio:
            best_ratio, best = ratio, canonical
    return best if best_ratio >= FUZZY_MIN_RATIO else None


def _catalog_candidates_for(kind: str, value: str) -> List[Candidate]:
    """Catalog records for a model value not among the retrieved candidates.

    Tries the exact catalog name first, then the closest catalog spelling, so a
    misspelling or alternate name the retrieval step missed is still resolved.
    """
    if kind == "country":
        country = _closest_country(value)
        return [{"type": "country", "value": country, "country": country, "state": ""}] if country else []
    normalized = _normalize(value)
    names = [normalized] if normalized in _INDEX.records(kind) else _fuzzy_names(kind, normalized)[:1]
    return [
        {"type": kind, "value": row[kind], "country": row["country"], "state": row["state"]}
        for name in names
        for row in _INDEX.records(kind).get(name, [])
    ]


def _source_names_location(kind: str, value: str, source_text: str) -> bool:
    """Confirm the extracted type/value is supported by the source phrase itself."""
    normalized_value = _normalize(value)
    source_candidates = _location_candidates(source_text)
    if any(
        candidate["type"] == kind and _normalize(candidate["value"]) == normalized_value
        for candidate in source_candidates
    ):
        return True
    if kind == "country":
        return _closest_country(source_text) == _resolve_country(value)
    if kind == "city":
        renamed = CITY_RENAMES.get(_normalize(source_text))
        return bool(renamed and _normalize(renamed) == normalized_value)
    return False


def _keep_catalog_candidates(payload: Any, candidates: List[Candidate]) -> List[LocationItem]:
    """Keep only model-produced countries, states and cities that exist in the catalog.

    A value is matched against the retrieved candidates first, then against
    the full catalog (exact name, then closest spelling). Values and parent
    contexts are rewritten from the matching catalog record; the model's own
    geography is never trusted. The payload is not mutated.
    """
    allowed: Dict[Tuple[str, str], List[Candidate]] = defaultdict(list)
    for candidate in candidates:
        allowed[(candidate["type"], _normalize(candidate["value"]))].append(candidate)
    named_countries = {
        _normalize(candidate["value"])
        for candidate in candidates
        if candidate["type"] == "country"
    }
    named_states = {
        _normalize(candidate["value"])
        for candidate in candidates
        if candidate["type"] == "state"
    }

    retained: List[LocationItem] = []
    for raw_item in _normalise_items(payload):
        item = dict(raw_item)
        kind = _clean(item.get("type")).lower()
        if kind in {"postcode", "location_type"}:
            retained.append(item)
            continue

        value = _clean(item.get("value"))
        country = _clean(item.get("country_context"))
        country = (_resolve_country(country) or country) if country else ""
        # For a county the parent must be named in the query. For a city or
        # state the model may pick the best-known place for an ambiguous name;
        # that choice is checked against the catalog below.
        if kind == "county" and country and _normalize(country) not in named_countries:
            country = ""
        if kind == "country":
            # Accept aliases such as "UK" / "USA" for a retrieved country.
            value = _resolve_country(value) or value
        if kind == "county":
            candidate_matches = allowed.get((kind, _normalize(value)))
            county_matches = candidate_matches or _catalog_candidates_for(kind, value)
            county_matches = [candidate for candidate in county_matches
                              if candidate["country"] == "United Kingdom"]
            if not county_matches or (
                not candidate_matches
                and not _source_names_location(kind, value, _clean(item.get("source_text")))
            ):
                continue
            if country and country != "United Kingdom":
                continue
            item["value"] = county_matches[0]["value"]
            item["country_context"] = "United Kingdom"
            item["state_context"] = ""
            retained.append(item)
            continue
        if kind not in {"country", "state", "city"}:
            continue
        candidate_matches = allowed.get((kind, _normalize(value)))
        # Prompt candidates are capped. Resolve exact names against the full
        # catalog so a truncated list cannot turn a shared name into one place.
        if kind in {"state", "city"} and _normalize(value) in _INDEX.records(kind):
            matches = _catalog_candidates_for(kind, value)
        else:
            matches = candidate_matches or _catalog_candidates_for(kind, value)
        if not candidate_matches and not _source_names_location(kind, value, _clean(item.get("source_text"))):
            continue

        state = _clean(item.get("state_context")) if kind == "city" else ""
        # Apply the model's parent choice only when the catalog confirms it;
        # otherwise fall back to every matching location.
        if country:
            narrowed = [c for c in matches if _normalize(country) == _normalize(c["country"])]
            if narrowed:
                matches = narrowed
            else:
                country = ""
        if state:
            narrowed = [c for c in matches if _normalize(state) == _normalize(c["state"])]
            if narrowed:
                matches = narrowed
            else:
                state = ""
        item["country_context"] = country
        item["state_context"] = state
        if not matches:
            continue

        item["value"] = matches[0]["value"]
        # Infer parent context only when the catalog identifies one location.
        if len(matches) == 1 and kind in {"city", "state"}:
            item["country_context"] = matches[0]["country"]
            item["state_context"] = matches[0]["state"] if kind == "city" else ""
        retained.append(item)
    return retained


# --- Filter construction --------------------------------------------------------

def _empty_filter(column: str) -> LocationFilter:
    return {"column_name": column, "inclusion": [], "exclusion": [], "reasoning": []}


def _add_value(
    filters: Dict[str, LocationFilter],
    column: str,
    fmt: str,
    value: Optional[str] = None,
    reason: Optional[str] = None,
) -> None:
    item = filters.setdefault(column, _empty_filter(column))
    target = "inclusion" if fmt == INCLUDE else "exclusion"
    if value and value not in item[target]:
        item[target].append(value)
    if reason and reason not in item["reasoning"]:
        item["reasoning"].append(reason)


def _source_is_in_query(normalized_query: str, source_text: str) -> bool:
    source = _normalize(source_text)
    return bool(source) and f" {source} " in f" {normalized_query} "


def _not_in_catalog(text: str) -> str:
    return f"'{text}' is not present in the supported location reference data"


def _sanitize_items(query: str, payload: Any) -> List[LocationItem]:
    """Normalize item fields and drop items whose source text is not in the query."""
    normalized_query = _normalize(query)
    valid: List[LocationItem] = []
    for item in _normalise_items(payload):
        entity_type = _clean(item.get("type")).lower()
        if entity_type not in ENTITY_TYPES:
            continue
        source_text = _clean(item.get("source_text", item.get("value")))
        if not _source_is_in_query(normalized_query, source_text):
            continue
        scope = _clean(item.get("scope") or SCOPE_OFFICE).lower()
        fmt = _clean(item.get("format") or INCLUDE).lower()
        valid.append({
            "type": entity_type,
            "source_text": source_text,
            "value": _clean(item.get("value")),
            "scope": scope if scope in FIELD_BY_SCOPE else SCOPE_OFFICE,
            "format": fmt if fmt in {INCLUDE, EXCLUDE} else INCLUDE,
            "country": _clean(item.get("country_context")),
            "state": _clean(item.get("state_context")),
        })
    return valid


def _add_state(filters: Dict[str, LocationFilter], item: LocationItem, column: str, country: Optional[str]) -> None:
    scope, fmt, source_text = item["scope"], item["format"], item["source_text"]
    matches = _matching_records("state", item["value"], country=country)
    state_names = {row["state"] for row in matches}
    countries = {row["country"] for row in matches}
    if not state_names:
        _add_value(filters, column, fmt, reason=_not_in_catalog(source_text))
        return

    # Keep the requested state and carry its polarity through every matching
    # parent country, including when the state name is shared across countries.
    for parent_country in sorted(countries):
        _add_value(filters, FIELD_BY_SCOPE[scope]["country"], fmt, value=parent_country)
    for state_name in sorted(state_names):
        _add_value(filters, column, fmt, value=state_name)


def _add_city(
    filters: Dict[str, LocationFilter],
    item: LocationItem,
    column: str,
    country: Optional[str],
    state: Optional[str],
) -> None:
    scope, fmt = item["scope"], item["format"]
    city_matches = _matching_records("city", item["value"], country=country, state=state)
    locations = {(row["country"], row["state"], row["city"]) for row in city_matches}
    if not locations:
        _add_value(filters, column, fmt, reason=_not_in_catalog(item["source_text"]))
        return
    # Carry the city's polarity through every matching parent. For duplicate
    # city names, this emits all matching countries and states in the same
    # include/exclude direction as the city.
    for parent_country in sorted({location[0] for location in locations}):
        _add_value(filters, FIELD_BY_SCOPE[scope]["country"], fmt, value=parent_country)
    for parent_state in sorted({location[1] for location in locations}):
        _add_value(filters, FIELD_BY_SCOPE[scope]["state"], fmt, value=parent_state)
    for city in sorted({location[2] for location in locations}):
        _add_value(filters, column, fmt, value=city)


def _build_filters(query: str, payload: Any) -> List[LocationFilter]:
    """Turn location items into validated, catalog-canonical filter blocks."""
    filters: Dict[str, LocationFilter] = {}
    items = _sanitize_items(query, payload)

    for item in items:
        entity_type, scope, fmt = item["type"], item["scope"], item["format"]
        source_text, value = item["source_text"], item["value"]

        if entity_type == "location_type":
            resolved = LOCATION_TYPE_LOOKUP.get(_normalize(value))
            if resolved:
                _add_value(filters, LOCATION_TYPE_COLUMN, fmt, value=resolved)
            else:
                _add_value(filters, LOCATION_TYPE_COLUMN, fmt,
                           reason=f"'{source_text}' is not a supported company location type")
            continue

        column = FIELD_BY_SCOPE[scope].get(entity_type)
        if not column:  # e.g. a postcode for hq/contact scope
            continue

        country_text, state_text = item["country"], item["state"]
        country = _resolve_country(country_text)
        if country_text and not country:
            _add_value(filters, column, fmt, reason=_not_in_catalog(country_text))
            continue

        if entity_type == "country":
            resolved_country = _resolve_country(value)
            if resolved_country:
                _add_value(filters, column, fmt, value=resolved_country)
            else:
                _add_value(filters, column, fmt, reason=_not_in_catalog(source_text))
            continue

        if entity_type == "postcode":
            postcode = value or source_text
            if _normalize(postcode) == _normalize(source_text) and any(char.isdecimal() for char in postcode):
                _add_value(filters, column, fmt, value=postcode)
            continue

        if entity_type == "county":
            county = _INDEX.counties.get(_normalize(value))
            if county:
                # Add the UK parent for a positive county selection. For an
                # excluded county, excluding the country would remove every
                # UK county, so keep that exclusion at county level only.
                if fmt == INCLUDE:
                    _add_value(filters, FIELD_BY_SCOPE[scope]["country"], INCLUDE,
                               value="United Kingdom")
                _add_value(filters, column, fmt, value=county)
            else:
                _add_value(filters, column, fmt, reason=_not_in_catalog(source_text))
            continue

        state: Optional[str] = None
        if state_text:
            state_names = {row["state"] for row in _matching_records("state", state_text, country=country)}
            if len(state_names) != 1:
                _add_value(filters, column, fmt,
                           reason=f"'{state_text}' is not a valid state for the requested country")
                continue
            state = next(iter(state_names))

        if entity_type == "state":
            _add_state(filters, item, column, country)
        else:
            _add_city(filters, item, column, country, state)

    return list(filters.values())


# --- LLM --------------------------------------------------------------------------

_client: Optional[LLMClient] = None


def _get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient(observation_name="global_extract_location")
    return _client


@lru_cache(maxsize=1)
def _prompt_template() -> Template:
    return Template(PROMPT_PATH.read_text(encoding="utf-8"))


def _render_system_prompt(candidates: Optional[List[Candidate]] = None) -> str:
    return _prompt_template().render(location_candidates=json.dumps(candidates or [], ensure_ascii=False))


async def _ask_llm(query: str, candidates: List[Candidate]) -> Optional[Any]:
    """LLM payload, or None when the call fails or times out."""
    try:
        return await asyncio.wait_for(
            _get_client().complete_json(
                prompt=query,
                system_prompt=_render_system_prompt(candidates),
                observation_name="global_extract_location",
            ),
            timeout=LLM_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.warning("Location LLM call timed out after %gs", LLM_TIMEOUT_SECONDS)
    except Exception:
        logger.exception("Location LLM call failed")
    return None


# --- Public API -----------------------------------------------------------------

async def extract_location_filters(query: str) -> List[LocationFilter]:
    """Extract location filters from a natural-language search request.

    Returns a list of filter blocks such as
    ``{"column_name": "office_city", "inclusion": ["London"], "exclusion": [], "reasoning": []}``
    for the office_*, hq_*, contact_* and office_location_type columns. Every
    country, state and city is a canonical name from the reference data; UK
    counties are canonical labels from ``Config/uk_counties.json``.
    ``reasoning`` explains values that could not be applied. Returns [] when
    the query names no location.
    """
    query = (query or "").strip()
    if not query:
        return []

    candidates = await asyncio.to_thread(_location_candidates, query)
    payload = await _ask_llm(query, candidates)
    return _build_filters(query, _keep_catalog_candidates(payload, candidates))
