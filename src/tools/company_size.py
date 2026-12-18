import logging
import json
import aiofiles
from pathlib import Path
from src.utils import LLMClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "prompts"
COLUMN = "company_employee_range"
ALLOWED_BANDS = ("10000+", "5001-10000", "1001-5000", "501-1000", "200-500", "51-200", "11-50", "2-10", "0-1")


def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))


def _validate(response):
    """Keep only this tool's column and only supported bands."""
    items = response if isinstance(response, list) else [response] if isinstance(response, dict) else []
    for item in items:
        if not (isinstance(item, dict) and item.get("column_name") == COLUMN):
            continue
        def clean(values):
            values = [v.strip() for v in (values or []) if isinstance(v, str)]
            return [v for v in ALLOWED_BANDS if v in values]
        reasoning = [r for r in (item.get("reasoning") or []) if isinstance(r, str)]
        return [{
            "column_name": COLUMN,
            "inclusion": clean(item.get("inclusion")),
            "exclusion": clean(item.get("exclusion")),
            "reasoning": reasoning,
        }]
    return []


async def global_extract_company_size_tool(user_input: str):
    """Extract the company employee-count filter."""
    print("----------------------------------------")
    print("[TOOL:global_extract_company_size] 🛠 INPUT:")
    print(user_input)

    print("[TOOL:global_extract_company_size] PROCESS:")
    print("Executing business logic...")

    try:
        async with aiofiles.open(PROMPTS_DIR / "company_size.jinja2", "r", encoding="utf-8") as f:
            template = await f.read()

        client = LLMClient(observation_name="global_extract_company_size")
        response = await client.complete_json(
            prompt=f"Input: {user_input}",
            system_prompt=template
        )

        print("[TOOL:global_extract_company_size] OUTPUT:")
        log_json(response)

        return _validate(response)
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"Company employee size extraction failed: {e}")
        return []
