import logging
import json
import aiofiles
from pathlib import Path
from src.utils import LLMClient

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "company_info.jinja2"

FOUNDING_YEAR_COLUMN = "company_founding_year"


def _is_year(value):
    return type(value) is int and 1000 <= value <= 9999


def _year_values(values):
    return {value for value in values if _is_year(value)} if isinstance(values, list) else set()


def _normalize_founding_year(item):
    inclusion = item.get("inclusion")
    exclusion = _year_values(item.get("exclusion"))
    bounds = None
    if isinstance(inclusion, dict):
        lower, upper = inclusion.get("min"), inclusion.get("max")
        if _is_year(lower) and _is_year(upper):
            bounds = {"min": min(lower, upper), "max": max(lower, upper)}
    return {
        **item,
        "inclusion": bounds if bounds is not None else sorted(_year_values(inclusion) - exclusion),
        "exclusion": sorted(exclusion),
    }


def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))

async def global_extract_company_info_tool(user_input: str):
    """Extract company identity, contact details, and founding years."""
    print("----------------------------------------")
    print("[TOOL:global_extract_company_info] 🛠 INPUT:")
    print(user_input)

    print("[TOOL:global_extract_company_info] PROCESS:")
    print("Executing business logic...")

    try:
        async with aiofiles.open(PROMPT_PATH, "r", encoding="utf-8") as f:
            template = await f.read()
        
        client = LLMClient(observation_name="global_extract_company_info")
        response = await client.complete_json(
            prompt=f"Input: {user_input}",
            system_prompt=template
        )
        
        if isinstance(response, list):
            response = [
                _normalize_founding_year(item)
                if isinstance(item, dict) and item.get("column_name") == FOUNDING_YEAR_COLUMN
                else item
                for item in response
            ]
        elif isinstance(response, dict) and response.get("column_name") == FOUNDING_YEAR_COLUMN:
            response = _normalize_founding_year(response)

        print("[TOOL:global_extract_company_info] OUTPUT:")
        log_json(response)
        
        return response
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"Company info extraction failed: {e}")
        return []
