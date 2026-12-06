"""Extract the explicitly requested company business-model category."""

import re
from typing import Optional


PRODUCTS_SERVICES_COLUMN = "Products_&_services"

_CATEGORY_PATTERNS = {
    "Product": re.compile(
        r"\b(?:products?[- ](?:based|focused|led)|products? companies|"
        r"companies (?:that|whose) (?:sell|offer|provide) products)\b",
        re.IGNORECASE,
    ),
    "Services": re.compile(
        r"\b(?:services?[- ]based|services? companies|"
        r"companies (?:that|whose) (?:sell|offer|provide) services)\b",
        re.IGNORECASE,
    ),
    "Solutions": re.compile(
        r"\b(?:solutions?[- ]based|solutions? companies|"
        r"companies (?:that|whose) (?:sell|offer|provide) solutions)\b",
        re.IGNORECASE,
    ),
}
_EXPLICIT_SERVICE_MODEL = re.compile(r"\bservices?[- ]based\b", re.IGNORECASE)
_PROFESSIONAL_SERVICES = re.compile(r"\bprofessional services\b", re.IGNORECASE)


def explicit_products_services_category(user_input: str) -> Optional[str]:
    """Return a category only when the query explicitly names that business model."""
    if _PROFESSIONAL_SERVICES.search(user_input) and not _EXPLICIT_SERVICE_MODEL.search(user_input):
        return None

    matches = [
        category
        for category, pattern in _CATEGORY_PATTERNS.items()
        if pattern.search(user_input)
    ]
    # The API field is single-valued. Keep it unset if the user asks for
    # multiple business-model categories in the same request.
    return matches[0] if len(matches) == 1 else None


async def global_extract_products_services_tool(user_input: str):
    """Return a single explicit Products/Services/Solutions category or null."""
    return [{
        "column_name": PRODUCTS_SERVICES_COLUMN,
        "value": explicit_products_services_category(user_input or ""),
    }]
