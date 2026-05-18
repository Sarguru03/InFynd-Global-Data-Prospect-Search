import json
import logging
from typing import Any

from src.global_data.AI_SIC_Code.SIC_ai_subsector import LLMClient as SICCodeClient, Config as SICCodeConfig

logger = logging.getLogger(__name__)

_sic_code_client = None


def get_sic_code_client() -> SICCodeClient:
    global _sic_code_client
    if _sic_code_client is None:
        _sic_code_client = SICCodeClient(SICCodeConfig())
    return _sic_code_client


def log_json(data: Any) -> None:
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))


async def global_classify_sic_code_tool(user_input: str) -> Any:
    """Classify SIC codes from user input using the AI SIC Code module."""
    print("----------------------------------------")
    print("[TOOL:global_classify_sic_code] INPUT:")
    print(user_input)

    print("[TOOL:global_classify_sic_code] PROCESS:")
    print("Executing SIC code classification...")

    try:
        client = get_sic_code_client()
        result = await client.classify_prompt(user_input)
        
        print("[TOOL:global_classify_sic_code] OUTPUT:")
        log_json(result)
        return {"result": result}
    except Exception as e:
        print("========================================")
        print("[ERROR] FAILURE")
        print(str(e))
        logger.error(f"SIC code classification failed: {e}")
        return {"error": str(e)}
