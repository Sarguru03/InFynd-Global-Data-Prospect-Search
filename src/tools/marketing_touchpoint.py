import logging
import json
import aiofiles
from pathlib import Path
from src.utils.llm import LLMClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "prompts"
ALLOWED_CONTACTABILITY = (
    "Company Emailable", "Company Phoneable", "Contact Emailable", "Contact Phoneable"
)


def _explicit_contactability(user_input, response=None):
    """Keep only canonical values explicitly named by the user."""
    requested = [value for value in ALLOWED_CONTACTABILITY if value.casefold() in user_input.casefold()]
    if requested:
        operator = "OR" if " or " in user_input.casefold() else "AND"
        return [{"column_name": "contactability", "inclusion": requested,
                 "operator": operator, "reasoning": []}]
    return response if isinstance(response, list) else []

def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))

async def global_extract_marketing_touchpoint_tool(user_input: str):
    """Extract company/contact contactability filters."""
    print("----------------------------------------")
    print("[TOOL:global_extract_marketing_touchpoint] 🛠 INPUT:")
    print(user_input)

    print("[TOOL:global_extract_marketing_touchpoint] PROCESS:")
    print("Executing business logic...")

    try:
        async with aiofiles.open(PROMPTS_DIR / "marketing_touchpoint.jinja2", "r", encoding="utf-8") as f:
            template = await f.read()
        
        client = LLMClient(observation_name="marketing touchpoint")
        response = await client.complete_json(
            prompt=f"Input: {user_input}",
            system_prompt=template
        )
        
        print("[TOOL:global_extract_marketing_touchpoint] OUTPUT:")
        log_json(response)
        
        return _explicit_contactability(user_input, response)
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"marketing touchpoint extraction failed: {e}")
        return _explicit_contactability(user_input)
