"""Suggest job titles, seniority, and functions from a natural-language query."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

from jinja2 import Template

from src.utils import LLMClient

logger = logging.getLogger(__name__)
MODULE_DIR = Path(__file__).resolve().parent
PROMPT_PATH = MODULE_DIR / "prompts" / "jobtitle_suggester.jinja2"
CONFIG_DIR = MODULE_DIR / "config"
_client: LLMClient | None = None


def _load_values(filename: str, key: str) -> List[str]:
    with (CONFIG_DIR / filename).open(encoding="utf-8") as handle:
        values = json.load(handle).get(key, [])
    return values if isinstance(values, list) else []


SENIORITY_LEVELS = _load_values("seniority_levels.json", "seniority")
FUNCTIONAL_LEVELS = _load_values("functionality_levels.json", "functional_level")


def _get_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient(observation_name="global_match_job_title")
    return _client


def _empty_result() -> Dict[str, Dict[str, List[str]]]:
    return {
        "contact_job_title": {"include": [], "exclude": [], "reasoning": []},
        "contact_job_level": {"include": [], "exclude": [], "reasoning": []},
        "contact_job_function": {"include": [], "exclude": [], "reasoning": []},
    }


def _clean_values(value: Any) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))


def _fallback_classification(query: str) -> Dict[str, Dict[str, List[str]]]:
    """Use exact configured labels when the model is temporarily unavailable."""
    result = _empty_result()
    normalized = query.casefold()
    fmt = "exclude" if re.search(r"\b(exclude|except|without|not)\b", normalized) else "include"
    aliases = {"vp": "Vice President", "v.p.": "Vice President", "ops": "Operations"}
    for level in SENIORITY_LEVELS:
        if re.search(rf"\b{re.escape(level.casefold())}\b", normalized):
            result["contact_job_level"][fmt].append(level)
    for alias, canonical in aliases.items():
        if re.search(rf"\b{re.escape(alias)}\b", normalized) and canonical not in result["contact_job_level"][fmt]:
            result["contact_job_level"][fmt].append(canonical)
    for function in FUNCTIONAL_LEVELS:
        if re.search(rf"\b{re.escape(function.casefold())}\b", normalized):
            result["contact_job_function"][fmt].append(function)

    has_level = bool(result["contact_job_level"][fmt])
    has_function = bool(result["contact_job_function"][fmt])
    if not (has_level and has_function):
        role = re.sub(r"^(?:find|show|search for|look for)\s+", "", query.strip(), flags=re.IGNORECASE)
        role = re.sub(r"\s+(?:contacts?|people|persons?)\s*$", "", role, flags=re.IGNORECASE)
        role = role.strip(" .,!?")
        if role:
            result["contact_job_title"][fmt] = [role]
    return result


def _normalise_response(payload: Any, query: str = "") -> Dict[str, Dict[str, List[str]]]:
    result = _empty_result()
    if not isinstance(payload, dict):
        return result
    for field in result:
        data = payload.get(field, {})
        if isinstance(data, dict):
            result[field] = {
                "include": _clean_values(data.get("include", [])),
                "exclude": _clean_values(data.get("exclude", [])),
                "reasoning": _clean_values(data.get("reasoning", [])),
            }

    has_level = bool(result["contact_job_level"]["include"] or result["contact_job_level"]["exclude"])
    has_function = bool(
        result["contact_job_function"]["include"]
        or result["contact_job_function"]["exclude"]
    )
    if has_level and has_function:
        result["contact_job_title"] = {"include": [], "exclude": [], "reasoning": []}
    elif not (result["contact_job_title"]["include"] or result["contact_job_title"]["exclude"]):
        # Keep the original role as a title filter when either classification
        # dimension is missing from the configured seniority/function lists.
        role = re.sub(r"^(?:find|show|search for|look for)\s+", "", query.strip(), flags=re.IGNORECASE)
        role = re.sub(r"\s+(?:contacts?|people|persons?)\s*$", "", role, flags=re.IGNORECASE)
        role = role.strip(" .,!?")
        if role:
            result["contact_job_title"]["include"] = [role]
    return result


async def suggest_job_titles(query: str) -> Dict[str, Dict[str, List[str]]]:
    """Return job-title suggestions and matching configured level/function labels."""
    query = (query or "").strip()
    if not query:
        return _empty_result()
    try:
        system_prompt = Template(PROMPT_PATH.read_text(encoding="utf-8")).render(
            seniority_levels=json.dumps(SENIORITY_LEVELS, ensure_ascii=False),
            functional_levels=json.dumps(FUNCTIONAL_LEVELS, ensure_ascii=False),
        )
        payload = await _get_client().complete_json(
            prompt=query,
            system_prompt=system_prompt,
            observation_name="global_match_job_title",
        )
        return _normalise_response(payload, query)
    except Exception:
        logger.exception("Job-title suggestion failed")
        return _fallback_classification(query)
