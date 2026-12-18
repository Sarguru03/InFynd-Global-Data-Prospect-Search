import logging
import json
import aiofiles
from pathlib import Path
from src.utils import LLMClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "prompts"

def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))

async def global_extract_contact_info_tool(user_input: str):
    """Extract explicitly named contacts."""
    print("----------------------------------------")
    print("[TOOL:global_extract_contact_info] 🛠 INPUT:")
    print(user_input)

    print("[TOOL:global_extract_contact_info] PROCESS:")
    print("Executing business logic...")

    try:
        async with aiofiles.open(PROMPTS_DIR / "contact.jinja2", "r", encoding="utf-8") as f:
            template = await f.read()
        
        client = LLMClient(observation_name="global_extract_contact_info")
        response = await client.complete_json(
            prompt=f"Input: {user_input}",
            system_prompt=template
        )
        
        print("[TOOL:global_extract_contact_info] OUTPUT:")
        log_json(response)
        
        items = response if isinstance(response, list) else [response]
        return [
            item for item in items
            if isinstance(item, dict) and item.get("column_name") == "contact_full_name"
        ]
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"Contact extraction failed: {e}")
        return []
