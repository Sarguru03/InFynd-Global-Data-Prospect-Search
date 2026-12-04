import logging
import json

from src.global_data.AI_Location import extract_location_filters

logger = logging.getLogger(__name__)

def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))

async def global_extract_location_tool(user_input: str):
    """Extract location filters."""
    print("----------------------------------------")
    print("[TOOL:global_extract_location] 🛠 INPUT:")
    print(user_input)

    logger.info(f"Location tool called with input: {user_input}")
    try:
        response = await extract_location_filters(user_input)
        
        print("[TOOL:global_extract_location] OUTPUT:")
        log_json(response)
        
        return response
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"Location extraction failed: {e}")
        return []
