"""Suggest job titles, seniority, and functions from a natural-language query."""

from __future__ import annotations

import json
import logging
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
    return list(dict.fromkeys(item.strip() for item in value if isinstance(item, str) and item.strip()))


def _normalise_response(payload: Any) -> Dict[str, Dict[str, List[str]]]:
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

    for field, catalog in (
        ("contact_job_level", SENIORITY_LEVELS),
        ("contact_job_function", FUNCTIONAL_LEVELS),
    ):
        canonical = {value.casefold(): value for value in catalog}
        for polarity in ("include", "exclude"):
            result[field][polarity] = list(dict.fromkeys(
                canonical[value.casefold()]
                for value in result[field][polarity]
                if value.casefold() in canonical
            ))

    has_level = bool(result["contact_job_level"]["include"] or result["contact_job_level"]["exclude"])
    has_function = bool(
        result["contact_job_function"]["include"]
        or result["contact_job_function"]["exclude"]
    )
    if has_level and has_function:
        result["contact_job_title"] = {"include": [], "exclude": [], "reasoning": []}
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
        return _normalise_response(payload)
    except Exception:
        logger.exception("Job-title suggestion failed")
        return _empty_result()
