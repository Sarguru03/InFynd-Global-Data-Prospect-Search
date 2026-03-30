import logging
import json
import aiofiles
from pathlib import Path
from src.utils.llm import LLMClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "prompts"

async def global_extract_marketing_touchpoint_tool(user_input: str):
    try:
        async with aiofiles.open(PROMPTS_DIR / "marketing_touchpoint.jinja2", "r", encoding="utf-8") as f:
            template = await f.read()
        
        client = LLMClient(observation_name="marketing touchpoint")
        response = await client.complete_json(
            prompt=f"Input: {user_input}",
            system_prompt=template
        )
        return response
    except Exception as e:
        logger.error(f"marketing touchpoint extraction failed: {e}")
        return []
