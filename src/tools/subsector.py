import json
import logging
from typing import Any

from src.global_data.AI_Subsector.new_ai_subsector import LLMClient as GlobalSubsectorClient, Config as GlobalSubsectorConfig
from src.global_data.AI_Subsector.ai_subsector_service import DEFAULT_SECTORS, DEFAULT_INDUSTRIES

logger = logging.getLogger(__name__)

_subsector_client = None


def get_subsector_client() -> GlobalSubsectorClient:
    global _subsector_client
    if _subsector_client is None:
        _subsector_client = GlobalSubsectorClient(GlobalSubsectorConfig())
    return _subsector_client


def log_json(data: Any) -> None:
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))


async def global_classify_subsector_tool(user_input: str) -> Any:
    """Classify subsector from user input."""
    print("----------------------------------------")
    print("[TOOL:global_classify_subsector] INPUT:")
    print(user_input)

    print("[TOOL:global_classify_subsector] PROCESS:")
    print("Executing business logic...")

    try:
        client = get_subsector_client()
        # Ensure we pass the required sectors and industries
        result = await client.classify_prompt(
            user_input, 
            sectors=DEFAULT_SECTORS, 
            industries=DEFAULT_INDUSTRIES
        )
        
        print("[TOOL:global_classify_subsector] OUTPUT:")
        log_json(result)
        return {"result": result}
    except Exception as e:
        print("========================================")
        print("[ERROR] FAILURE")
        print(str(e))
        logger.error(f"Subsector classification extraction failed: {e}")
        return {"error": str(e)}
