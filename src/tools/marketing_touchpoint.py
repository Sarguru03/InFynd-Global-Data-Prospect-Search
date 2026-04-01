import logging
import json
import aiofiles
from pathlib import Path
from src.utils.llm import LLMClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "prompts"

def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))

async def global_extract_marketing_touchpoint_tool(user_input: str):
    """Extract marketing touchpoint filters (marketable, contacts per company)."""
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
        
        return response
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"marketing touchpoint extraction failed: {e}")
        return []
