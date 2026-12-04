import json
import logging
from typing import Any

from src.global_data.AI_Industry import classify_industry_query

logger = logging.getLogger(__name__)


def log_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False))


async def global_classify_industry_tool(user_input: str) -> Any:
    """Classify company activity using only the AI_Industry reference files."""
    print("----------------------------------------")
    print("[TOOL:global_classify_industry] INPUT:")
    print(user_input)
    try:
        result = await classify_industry_query(user_input)
        wrapped = {"result": [result]}
        print("[TOOL:global_classify_industry] OUTPUT:")
        log_json(wrapped)
        return wrapped
    except Exception as exc:
        logger.exception("Industry filter extraction failed")
        return {"error": str(exc)}
