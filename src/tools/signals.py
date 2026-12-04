"""Intent-signal extraction tool for the global orchestrator."""

import logging
from typing import Any

from src.global_data.AI_Signals.signals_classifier import (
    classify_intent_signals,
    query_mentions_signal_catalog,
    query_requests_signal_filter,
)

logger = logging.getLogger(__name__)


async def global_extract_signals_tool(user_input: str) -> Any:
    """Return validated intent_category and intent_topic filter blocks."""
    try:
        filters = await classify_intent_signals(user_input)
        return [
            {"column_name": column, "inclusion": value["include"], "exclusion": value["exclude"], "reasoning": []}
            for column, value in filters.items()
        ]
    except Exception as exc:
        logger.exception("Intent-signal extraction failed")
        return {"error": str(exc)}
