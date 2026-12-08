import logging
import json
import aiofiles
from pathlib import Path
from src.utils import LLMClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "prompts"
COMPANY_CONTACTABILITY = ("Company Emailable", "Contact Emailable", "Contact Phoneable")
PEOPLE_CONTACTABILITY = ("Emailable", "Phoneable")


def _validate_contactability(response):
    """Keep only allowed values, all from one data type (company or people)."""
    items = response if isinstance(response, list) else [response] if isinstance(response, dict) else []
    for item in items:
        if not (isinstance(item, dict) and item.get("column_name") == "contactability"):
            continue
        values = item.get("inclusion") or []
        values = list(dict.fromkeys(v.strip() for v in values if isinstance(v, str)))
        company = [v for v in COMPANY_CONTACTABILITY if v in values]
        people = [v for v in PEOPLE_CONTACTABILITY if v in values]
        if company and people:
            logger.warning(f"Mixed company/people contactability values dropped: {values}")
            return []
        requested = company or people
        if not requested:
            return []
        operator = "OR" if str(item.get("operator", "")).upper() == "OR" else "AND"
        return [{"column_name": "contactability", "inclusion": requested,
                 "operator": operator, "reasoning": []}]
    return []


def _fallback_contactability(user_input):
    """Used only when the LLM call fails: exact company labels named by the user."""
    requested = [v for v in COMPANY_CONTACTABILITY if v.casefold() in user_input.casefold()]
    if not requested:
        return []
    operator = "OR" if " or " in user_input.casefold() else "AND"
    return [{"column_name": "contactability", "inclusion": requested,
             "operator": operator, "reasoning": []}]

def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))

async def global_extract_contactability_tool(user_input: str):
    """Extract company/contact contactability filters."""
    print("----------------------------------------")
    print("[TOOL:global_extract_contactability] 🛠 INPUT:")
    print(user_input)

    print("[TOOL:global_extract_contactability] PROCESS:")
    print("Executing business logic...")

    try:
        async with aiofiles.open(PROMPTS_DIR / "contactability.jinja2", "r", encoding="utf-8") as f:
            template = await f.read()
        
        client = LLMClient(observation_name="global_extract_contactability")
        response = await client.complete_json(
            prompt=f"Input: {user_input}",
            system_prompt=template
        )
        
        print("[TOOL:global_extract_contactability] OUTPUT:")
        log_json(response)
        
        return _validate_contactability(response)
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error("Contactability extraction failed: %s", e)
        return _fallback_contactability(user_input)
