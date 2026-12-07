"""Orchestrator tool for SIC code classification."""

import logging
from typing import Any

from src.global_data.AI_SIC import classify_sic_codes

logger = logging.getLogger(__name__)


async def global_extract_sic_code_tool(user_input: str) -> Any:
    """Extract catalog-backed SIC code filters from the user request."""
    try:
        return await classify_sic_codes(user_input)
    except Exception as exc:
        logger.exception("SIC code filter extraction failed")
        return {"error": str(exc)}
