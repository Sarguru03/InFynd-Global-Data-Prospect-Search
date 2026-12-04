"""Job-title extraction tool backed by the AI_Jobtitle package interface."""

import json
import logging
from typing import Any

from src.global_data.AI_Jobtitle import suggest_job_titles

logger = logging.getLogger(__name__)


async def global_match_job_title_tool(query: str) -> Any:
    """Generate title, seniority, and function filters from a query."""
    try:
        response = await suggest_job_titles(query)
        matches = [
            {"title": title, "column": "contact_job_title"}
            for title in response["contact_job_title"]["include"]
        ]
        excluded = response["contact_job_title"]["exclude"]
        result = {"matches": matches, "excluded": excluded, "raw": response}
        logger.info("Job-title suggestions: %s", json.dumps(result, ensure_ascii=False))
        return result
    except Exception as exc:
        logger.exception("Job-title suggestion tool failed")
        return {"error": str(exc)}
