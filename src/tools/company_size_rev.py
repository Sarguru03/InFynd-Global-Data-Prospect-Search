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

async def global_extract_company_size_rev_tool(user_input: str):
    """Extract company size and revenue/turnover filters."""
    print("----------------------------------------")
    print("[TOOL:global_extract_company_size_rev] 🛠 INPUT:")
    print(user_input)

    print("[TOOL:global_extract_company_size_rev] PROCESS:")
    print("Executing business logic...")

    try:
        async with aiofiles.open(PROMPTS_DIR / "company_size_rev.jinja2", "r", encoding="utf-8") as f:
            template = await f.read()
        
        client = LLMClient(observation_name="global_extract_company_size_rev")
        response = await client.complete_json(
            prompt=f"Input: {user_input}",
            system_prompt=template
        )
        
        print("[TOOL:global_extract_company_size_rev] OUTPUT:")
        log_json(response)
        
        return response
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"Company size and revenue extraction failed: {e}")
        return []
