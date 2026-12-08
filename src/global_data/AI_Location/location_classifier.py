"""Extract and validate location filters using the supplied global reference data.

Pipeline for one query:

1. Deterministic pass (CPU-bound, run off the event loop):
   - retrieve catalog candidates (exact n-gram matches plus fuzzy trigram
     matches for misspellings), used as hints for the LLM;
   - resolve exact countries, states, UK counties, cities, postcodes and location
     types directly from the catalog, deriving parent filters from its matches.
2. Every query goes to the LLM. It extracts each location with its scope and
   include/exclude polarity, and corrects misspellings and alternate names
   ("Califrnia" -> California, "Bangalore" -> Bengaluru).
3. Each LLM value is validated against the catalog: retrieved candidates
   first, then an exact catalog lookup, then the closest catalog spelling.
   Values with no catalog match are dropped, so the LLM cannot invent places.
4. Gaps are filled with catalog-backed deterministic matches. If the LLM
   fails or times out, the deterministic result is used instead.

Every value returned is validated against the location catalog and the UK county label catalog.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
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

# A location item as produced by the LLM or the deterministic pass.
LocationItem = Dict[str, Any]
# A catalog candidate: {"type", "value", "country", "state"}.
Candidate = Dict[str, str]
# A filter block: {"column_name", "inclusion", "exclusion", "reasoning"}.
LocationFilter = Dict[str, Any]
# (start_word_index, end_word_index, normalized_span)
WordSpan = Tuple[int, int, str]

# --- Tunables -----------------------------------------------------------------

# Upper bound for the LLM call; the deterministic result is used on timeout.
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
_LOCATION_TYPE_PHRASES = sorted(LOCATION_TYPE_LOOKUP.items(), key=lambda kv: len(kv[0]), reverse=True)

# Common English/query words that happen to collide with 2-3 char place names
# (e.g. "as", "bar", "bay", "est", "man", "new", "old") or should be skipped in fuzzy search.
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

_EXCLUSION_CUE_RE = re.compile(
    r"\b(exclude|excludes|excluded|excluding|except|without|remove|not|unless|outside|apart\s+from|other\s+than)\b"
)
_EXCLUSION_WORDS = frozenset({
    "exclude", "excludes", "excluded", "excluding", "except", "without",
    "remove", "not", "unless", "outside",
})
_EXCLUSION_PAIRS = frozenset({("apart", "from"), ("other", "than")})
# Words that end the reach of an earlier exclusion cue ("not in X but in Y").
_POLARITY_RESET_WORDS = frozenset({"but", "include", "includes", "including", "only", "also", "plus"})

_HQ_SCOPE_RE = re.compile(r"\b(headquartered|headquarters|hq)\b")
_CONTACT_SCOPE_RE = re.compile(r"\b(contact|contacts|contat|contats|people|person|persons)\b")
_OFFICE_SCOPE_RE = re.compile(r"\b(office|offices|branch|single\s+site|single\s+location|head\s+office)\b")
# Contactability labels ("Contact Emailable", "emailable contacts") describe
# reachable channels, not where contacts are located, so they must not switch
# the location scope to "contact".
_CONTACTABILITY_PHRASE_RE = re.compile(
    r"\b(?:contacts?\s+(?:emailable|phoneable)|(?:emailable|phoneable)\s+contacts?)\b"
)

_LABELLED_POSTCODE_RE = re.compile(
    r"\b(?:postcode|postal\s+code|zip\s+code)\s*[:#]?\s*([A-Z0-9]{2,4}\s?[A-Z0-9]{2,4})\b",
    re.IGNORECASE,
)
_UK_POSTCODE_RE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2})\b", re.IGNORECASE)
_UK_POSTCODE_PREFIX_RE = re.compile(r"^[A-Z]{1,2}\d", re.IGNORECASE)


# --- Text helpers ---------------------------------------------------------------

@lru_cache(maxsize=65536)
def _normalize(value: str) -> str:
    """Casefold, strip accents, and collapse non-alphanumerics to single spaces."""
    folded = unicodedata.normalize("NFKD", value.casefold())
    unaccented = "".join(char for char in folded if not unicodedata.combining(char))
    return re.sub(r"[^a-z0-9]+", " ", unaccented).strip()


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


def _scope_text(normalized_query: str) -> str:
    """Normalized query with contactability labels removed, for scope detection."""
    return _CONTACTABILITY_PHRASE_RE.sub(" ", normalized_query)


def _detect_scope(normalized_query: str) -> str:
    text = _scope_text(normalized_query)
    if _HQ_SCOPE_RE.search(text):
        return SCOPE_HQ
    if _CONTACT_SCOPE_RE.search(text):
        return SCOPE_CONTACT
    return SCOPE_OFFICE


def _format_at(words: List[str], index: int) -> str:
    """Polarity of the location starting at words[index].

    A location is excluded only when an exclusion cue precedes it with no
    reset word ("but", "including", ...) in between.
    """
    for i in range(index - 1, -1, -1):
        word = words[i]
        if word in _POLARITY_RESET_WORDS:
            return INCLUDE
        if word in _EXCLUSION_WORDS or (i + 1 < len(words) and (word, words[i + 1]) in _EXCLUSION_PAIRS):
            return EXCLUDE
    return INCLUDE


def _find_token_index(words: List[str], phrase: str) -> int:
    """Index of the first word of phrase in words, or len(words) if absent."""
    target = _normalize(phrase).split()
    for start in range(len(words) - len(target) + 1):
        if target and words[start:start + len(target)] == target:
            return start
    return len(words)


def _clean(value: Any) -> str:
    return str(value if value is not None else "").strip()


def _make_item(
    kind: str,
    value: str,
    source_text: str,
    scope: str,
    fmt: str,
    country: str = "",
    state: str = "",
) -> LocationItem:
    return {
        "type": kind,
        "value": value,
        "source_text": source_text,
        "country_context": country,
        "state_context": state,
        "scope": scope,
        "format": fmt,
    }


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
    for row in records:
        if row.get("state"):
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
    for start, end, span in _iter_word_spans(words, _INDEX.max_country_words):
        if _overlaps(start, end, used_tokens):
            continue
        canonical = _INDEX.country_lookup.get(span)
        if canonical:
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


# --- Deterministic resolution ---------------------------------------------------

def _find_postcode(query: str) -> Optional[str]:
    match = _LABELLED_POSTCODE_RE.search(query)
    # A real postcode always contains a digit ("postcode area BS" is not one).
    if match and re.search(r"\d", match.group(1)):
        return match.group(1)
    match = _UK_POSTCODE_RE.search(query)
    return match.group(1) if match else None


def _fallback_location_items(query: str) -> List[LocationItem]:
    """Resolve named catalog locations with exact n-gram lookups (no LLM)."""
    normalized_query = _normalize(query)
    words = normalized_query.split()
    scope = _detect_scope(normalized_query)
    postcode = _find_postcode(query)
    items: List[LocationItem] = []
    used_tokens: Set[int] = set()
    county_tokens: Set[int] = set()

    # Countries first: they give context that disambiguates states and cities.
    for start, end, span, canonical in _exact_country_matches(words):
        used_tokens.update(range(start, end))
        items.append(_make_item("country", canonical, span, scope, _format_at(words, start)))

    query_country = next((item["value"] for item in items if item["type"] == "country"), None)
    all_spans = _iter_word_spans(
        words, max(_INDEX.max_state_words, _INDEX.max_county_words, _INDEX.max_city_words)
    )
    possible_city_spans = [
        (start, end, span)
        for start, end, span in all_spans
        if span in _INDEX.cities
        and not _is_exact_match_noise(start, end, span)
        and (
            not query_country
            or any(row["country"] == query_country for row in _INDEX.cities[span])
        )
    ]
    # County labels come only from the UK dropdown. Resolve them when the
    # query has no conflicting country context; UK is added during filter build.
    if not query_country or query_country == "United Kingdom":
        for start, end, span in _iter_word_spans(words, _INDEX.max_county_words):
            if _is_exact_match_noise(start, end, span) or _overlaps(start, end, used_tokens):
                continue
            if any(
                city_start <= start and end <= city_end and city_end - city_start > end - start
                for city_start, city_end, _city_span in possible_city_spans
            ):
                continue
            canonical = _INDEX.counties.get(span)
            if canonical:
                used_tokens.update(range(start, end))
                county_tokens.update(range(start, end))
                items.append(_make_item(
                    "county", canonical, canonical, scope, _format_at(words, start),
                    country="United Kingdom",
                ))

    # A UK postcode disambiguates names such as Bristol when no country is given.
    if postcode and _UK_POSTCODE_PREFIX_RE.match(postcode):
        query_country = query_country or _INDEX.country_lookup.get("united kingdom")

    mentioned_states: List[str] = []
    for start, end, span in _iter_word_spans(words, _INDEX.max_state_words):
        if _is_exact_match_noise(start, end, span) or _overlaps(start, end, used_tokens):
            continue
        rows = _INDEX.states.get(span)
        if not rows:
            continue
        # Without a country, a name that is also a city (e.g. "Manchester") is
        # treated as the city, not an unexpected state such as Manchester, Jamaica.
        if not query_country and span in _INDEX.cities:
            parent_of_another_city = any(
                (city_start, city_end) != (start, end)
                and any(row["state"] == rows[0]["state"] for row in _INDEX.cities[city_span])
                for city_start, city_end, city_span in possible_city_spans
            )
            if not parent_of_another_city:
                continue
        canonical = rows[0]["state"]
        matches = _matching_records("state", canonical, country=query_country)
        locations = {(row["country"], row["state"]) for row in matches}
        if not locations:
            continue
        used_tokens.update(range(start, end))
        if canonical not in mentioned_states:
            mentioned_states.append(canonical)
            items.append(_make_item(
                "state", canonical, canonical, scope, _format_at(words, start),
                country=query_country or (matches[0]["country"] if len(locations) == 1 else ""),
            ))
    query_state = mentioned_states[0] if len(mentioned_states) == 1 else None
    if not query_country and mentioned_states:
        state_countries = {
            row["country"]
            for state_name in mentioned_states
            for row in _matching_records("state", state_name)
        }
        if len(state_countries) == 1:
            query_country = next(iter(state_countries))

    # A non-UK parent means a same-named UK county is not the requested place.
    if query_country and query_country != "United Kingdom":
        items = [item for item in items if item["type"] != "county"]
        used_tokens.difference_update(county_tokens)
        county_tokens.clear()

    seen_cities: Set[Tuple[str, str, str]] = set()
    for start, end, span in all_spans:
        if _is_exact_match_noise(start, end, span) or _overlaps(start, end, used_tokens - county_tokens):
            continue
        if query_country == "United Kingdom" and _overlaps(start, end, county_tokens):
            continue
        rows = _INDEX.cities.get(span)
        if not rows:
            continue
        locations = {
            (row["country"], row["state"], row["city"])
            for row in rows
            if (not query_country or row["country"] == query_country)
            and (not query_state or row["state"] == query_state)
        }
        if not locations:
            continue
        used_tokens.update(range(start, end))
        if len(locations) == 1:
            key = next(iter(locations))
            country, state, city = key
        else:
            # Same name in several places: keep one city item with empty
            # parent context rather than reporting an ambiguity error.
            city = sorted(locations)[0][2]
            key, country, state = ("", "", city), "", ""
        if key not in seen_cities:
            seen_cities.add(key)
            items.append(_make_item(
                "city", city, city, scope, _format_at(words, start), country=country, state=state,
            ))

    if postcode:
        items.append(_make_item(
            "postcode", postcode, postcode, SCOPE_OFFICE,
            _format_at(words, _find_token_index(words, postcode)),
        ))

    seen_location_types: Set[str] = set()
    for phrase, canonical in _LOCATION_TYPE_PHRASES:
        if canonical not in seen_location_types and re.search(rf"\b{re.escape(phrase)}\b", normalized_query):
            seen_location_types.add(canonical)
            items.append(_make_item(
                "location_type", canonical, phrase, SCOPE_OFFICE,
                _format_at(words, _find_token_index(words, phrase)),
            ))
    return items


def _prepare_location_inputs(query: str) -> Tuple[List[Candidate], List[LocationItem]]:
    """CPU-bound candidate retrieval and deterministic resolution (run in a thread)."""
    return _location_candidates(query), _fallback_location_items(query)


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
        # A model-supplied parent is valid only if that parent also appeared
        # in the query. Unique parents are inferred below from catalog data.
        if country and _normalize(country) not in named_countries:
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
        matches = candidate_matches or _catalog_candidates_for(kind, value)
        if not candidate_matches and not _source_names_location(kind, value, _clean(item.get("source_text"))):
            continue

        state = _clean(item.get("state_context"))
        if state and _normalize(state) not in named_states:
            state = ""
        item["country_context"] = country
        item["state_context"] = state
        if country:
            matches = [c for c in matches if _normalize(country) == _normalize(c["country"])]
        if state:
            matches = [c for c in matches if _normalize(state) == _normalize(c["state"])]
        if not matches:
            continue

        item["value"] = matches[0]["value"]
        # Infer parent context only when the catalog identifies one location.
        if len(matches) == 1 and kind in {"city", "state"}:
            item["country_context"] = matches[0]["country"]
            item["state_context"] = matches[0]["state"] if kind == "city" else ""
        retained.append(item)
    return retained


def _keep_literal_name_in_named_parent(items: List[LocationItem]) -> None:
    """Undo a rename when the user's own spelling is a real city in a parent they named.

    "Madras, Oregon" must stay Madras (Oregon), not become Chennai, even if
    the model applied the Madras -> Chennai rename.
    """
    named_parents = {
        _normalize(_clean(item.get("value")))
        for item in items
        if _clean(item.get("type")).lower() in {"state", "country"}
    }
    if not named_parents:
        return
    for item in items:
        if _clean(item.get("type")).lower() != "city":
            continue
        source = _normalize(_clean(item.get("source_text")))
        if not source or source == _normalize(_clean(item.get("value"))):
            continue
        rows = [
            row for row in _INDEX.cities.get(source, [])
            if _normalize(row["state"]) in named_parents or _normalize(row["country"]) in named_parents
        ]
        if len({(row["country"], row["state"]) for row in rows}) == 1:
            item["value"] = rows[0]["city"]
            item["country_context"] = rows[0]["country"]
            item["state_context"] = rows[0]["state"]


def _correct_contactability_scope(query: str, items: List[LocationItem]) -> None:
    """Switch "contact" scope back to "office" when the only contact cue is a contactability label."""
    if _CONTACT_SCOPE_RE.search(_scope_text(_normalize(query))):
        return
    for item in items:
        if _clean(item.get("scope")).lower() == SCOPE_CONTACT:
            item["scope"] = SCOPE_OFFICE


def _merge_fallback_items(extracted: List[LocationItem], fallback: List[LocationItem]) -> List[LocationItem]:
    """Fill gaps in the model's answer with deterministic matches.

    Every deterministic match was also shown to the model as a candidate, so a
    missing one was usually rejected on purpose (e.g. "for sale", "reading
    list"). Only catalog-valid matches recognized from the query are re-added,
    never a second scope for a place the model already returned, nor a match on
    words the model already resolved (e.g. "Calcutta" returned as Kolkata).
    """
    extracted_keys = {(_clean(item.get("type")).lower(), _normalize(_clean(item.get("value")))) for item in extracted}
    covered_texts = [
        (_clean(item.get("type")).lower(), _normalize(_clean(item.get("source_text"))))
        for item in extracted
        if _normalize(_clean(item.get("source_text")))
    ]

    def already_covered(item: LocationItem) -> bool:
        kind = _clean(item.get("type")).lower()
        text = _normalize(_clean(item.get("source_text")))
        for covered_kind, covered in covered_texts:
            # Preserve both matches when a name is a UK county and a city.
            if {kind, covered_kind} == {"city", "county"}:
                continue
            if text in covered or covered in text:
                return True
        return False

    def catalog_valid(item: LocationItem) -> bool:
        kind = item.get("type", "")
        if kind == "city":
            return bool(_matching_records(
                "city", item.get("value", ""),
                country=item.get("country_context") or None,
                state=item.get("state_context") or None,
            ))
        if kind == "state":
            return bool(_matching_records("state", item.get("value", ""), country=item.get("country_context") or None))
        if kind == "county":
            return True
        return kind == "country"

    return extracted + [
        item for item in fallback
        if catalog_valid(item)
        and not already_covered(item)
        and (_clean(item.get("type")).lower(), _normalize(_clean(item.get("value")))) not in extracted_keys
    ]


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
    return bool(source_text) and _normalize(source_text) in normalized_query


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

    named_countries = {
        _resolve_country(item["value"])
        for item in items
        if item["type"] == "country" and _resolve_country(item["value"])
    }
    named_states = {
        _normalize(item["value"]): item["value"]
        for item in items
        if item["type"] == "state"
    }
    states_used_as_city_parents: Set[str] = set()
    for item in items:
        if item["type"] != "city":
            continue
        for state_key, state_name in named_states.items():
            if _normalize(item["value"]) == state_key:
                continue
            if _matching_records(
                "city", item["value"], country=item["country"] or None, state=state_name,
            ):
                states_used_as_city_parents.add(state_key)
    if states_used_as_city_parents:
        items = [
            item for item in items
            if not (
                item["type"] == "city"
                and _normalize(item["value"]) in states_used_as_city_parents
            )
        ]
    explicit_parent_countries = set(named_countries)
    for item in items:
        if item["type"] != "state":
            continue
        if item["country"]:
            explicit_parent_countries.add(item["country"])
        else:
            explicit_parent_countries.update(
                row["country"] for row in _matching_records("state", item["value"])
            )
    parent_context_country = (
        next(iter(explicit_parent_countries))
        if len(explicit_parent_countries) == 1
        else None
    )
    if parent_context_country and parent_context_country != "United Kingdom":
        items = [item for item in items if item["type"] != "county"]
    county_names = {
        _normalize(item["value"])
        for item in items
        if item["type"] == "county"
    }

    # Apply named query context to city matches even when the model left its
    # context fields empty. This narrows a shared name to the named parent.
    for item in items:
        if item["type"] not in {"state", "city"}:
            continue
        if not item["country"] and len(named_countries) == 1:
            item["country"] = next(iter(named_countries))
        if item["type"] == "city" and not item["state"] and len(named_states) == 1:
            item["state"] = next(iter(named_states.values()))
        if not item["country"] and item["state"]:
            state_countries = {
                row["country"]
                for row in _matching_records("state", item["state"])
            }
            if len(state_countries) == 1:
                item["country"] = next(iter(state_countries))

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
            _add_value(filters, column, fmt, value=value or source_text)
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
            # In UK context, a shared UK county/city name resolves to the
            # county filter. Without that context, keep both catalog matches.
            if (
                entity_type == "city"
                and parent_context_country == "United Kingdom"
                and _normalize(value) in county_names
            ):
                continue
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
        logger.warning("Location LLM call timed out after %gs; using deterministic matches", LLM_TIMEOUT_SECONDS)
    except Exception:
        logger.exception("Location LLM call failed; using deterministic matches")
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

    candidates, deterministic = await asyncio.to_thread(_prepare_location_inputs, query)

    payload = await _ask_llm(query, candidates)
    if payload is None:
        return _build_filters(query, deterministic)

    extracted = _keep_catalog_candidates(payload, candidates)
    _keep_literal_name_in_named_parent(extracted)
    _correct_contactability_scope(query, extracted)
    if not extracted:
        return _build_filters(query, deterministic)
    if _EXCLUSION_CUE_RE.search(_normalize(query)):
        # Preserve model polarity for ordinary locations. UK counties are a
        # separately catalogued label set, so restore exact county matches and
        # any same-name city match the model omitted using deterministic polarity.
        county_fallback = [item for item in deterministic if item["type"] == "county"]
        county_sources = {_normalize(item["source_text"]) for item in county_fallback}
        overlapping_cities = [
            item for item in deterministic
            if item["type"] == "city" and _normalize(item["source_text"]) in county_sources
        ]
        named_parent_fallback = (
            [item for item in deterministic if item["type"] in {"country", "state"}]
            if overlapping_cities
            else []
        )
        return _build_filters(
            query,
            _merge_fallback_items(extracted, county_fallback + overlapping_cities + named_parent_fallback),
        )
    return _build_filters(query, _merge_fallback_items(extracted, deterministic))
