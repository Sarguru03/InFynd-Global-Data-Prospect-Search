"""Extract the explicitly requested company business-model category."""

import logging
from functools import lru_cache
from pathlib import Path

from src.utils import LLMClient

logger = logging.getLogger(__name__)
PRODUCTS_SERVICES_COLUMN = "Products_&_services"
PROMPT_PATH = Path(__file__).resolve().parents[1] / "prompts" / "products_services.jinja2"
_CATEGORIES = ("Product", "Services", "Solutions")


@lru_cache(maxsize=1)
def _load_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


async def global_extract_products_services_tool(user_input: str):
    """Return one model-selected business-model category or null."""
    value = None
    if user_input and user_input.strip():
        try:
            client = LLMClient(observation_name="global_extract_products_services")
            result = await client.complete_json(prompt=user_input, system_prompt=_load_prompt())
            if isinstance(result, dict) and result.get("value") in _CATEGORIES:
                value = result["value"]
        except Exception:
            logger.exception("Business-model extraction failed")
    return [{"column_name": PRODUCTS_SERVICES_COLUMN, "value": value}]
