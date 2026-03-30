import logging
import json
import aiofiles
from pathlib import Path
from src.utils.llm import LLMClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "prompts"

async def global_extract_location_tool(user_input: str):
    logger.info(f"Location tool called with input: {user_input}")
    try:
        async with aiofiles.open(PROMPTS_DIR / "location.jinja2", "r", encoding="utf-8") as f:
            template = await f.read()
        
        client = LLMClient(observation_name="extract_location")
        response = await client.complete_json(
            prompt=f"Input: {user_input}",
            system_prompt=template
        )
        return response
    except Exception as e:
        logger.error(f"Location extraction failed: {e}")
        return []
