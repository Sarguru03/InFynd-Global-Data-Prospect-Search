import logging
import asyncio
from src.global_data.AI_Subsector.new_ai_subsector import LLMClient as GlobalSubsectorClient, Config as GlobalSubsectorConfig
from src.global_data.AI_Subsector.ai_subsector_service import DEFAULT_SECTORS, DEFAULT_INDUSTRIES

logger = logging.getLogger(__name__)

_subsector_client = None

def get_subsector_client():
    global _subsector_client
    if _subsector_client is None:
        _subsector_client = GlobalSubsectorClient(GlobalSubsectorConfig())
    return _subsector_client

async def global_classify_subsector_tool(user_input: str):
    """Classify subsector from user input."""
    try:
        client = get_subsector_client()
        # Ensure we pass the required sectors and industries
        result = await client.classify_prompt(
            user_input, 
            sectors=DEFAULT_SECTORS, 
            industries=DEFAULT_INDUSTRIES
        )
        return {"result": result}
    except Exception as e:
        logger.error(f"Subsector classification extraction failed: {e}")
        return {"error": str(e)}
