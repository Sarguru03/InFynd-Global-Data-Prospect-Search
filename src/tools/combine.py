import copy
import json
import logging
from typing import Any, Dict, List

from .company_info import FOUNDING_YEAR_COLUMN

logger = logging.getLogger(__name__)

# Default filter structures for all potential columns (Ensures consistent output for conversational agent)
COLUMN_DEFAULTS = {
    "contactability": {"inclusion": [], "operator": "AND", "reasoning": []},
    "Products_&_services": {"value": None},
    "inclusion_exclusion_default": {"inclusion": [], "exclusion": [], "reasoning": []}
}

ALL_FILTER_COLUMNS = [
    "office_country", "office_state", "office_county", "office_city", "office_postcode", "office_location_type",
    "hq_country", "hq_state", "hq_county", "hq_city",
    "contact_country", "contact_state", "contact_county", "contact_city",
    "company_employee_range", "company_revenue_range", FOUNDING_YEAR_COLUMN,
    "company_name", "website_url", "company_type", "company_sic_code", "company_primary_phone", "company_primary_email",
    "Products_&_services",
    "contact_full_name", "contact_job_title", "contact_job_function", "contact_job_level",
    "contactability",
    "company_sector", "company_industry", "industry_keyword",
    "intent_category", "intent_topic",
]

JOB_FILTER_COLUMNS = ("contact_job_title", "contact_job_function", "contact_job_level")
INDUSTRY_FILTER_MAPPING = {
    "company_sector": "company_sector",
    "company_industry": "company_industry",
    "industry_keyword": "industry_keyword",
}
MERGE_LIST_KEYS = ("inclusion", "exclusion", "reasoning")


def _process_matches(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Handle Job Title Matcher output with contact_job_title, contact_job_function, and contact_job_level."""
    raw = res.get("raw", {})
    items = []
    
    # Process all three job columns from the raw response
    for col_key in JOB_FILTER_COLUMNS:
        if col_key in raw:
            inc = raw[col_key].get("include", [])
            exc = raw[col_key].get("exclude", [])
            if inc or exc:
                items.append({
                    "column_name": col_key,
                    "inclusion": list(dict.fromkeys(inc)),
                    "exclusion": list(dict.fromkeys(exc)),
                    "reasoning": raw[col_key].get("reasoning", [])
                })
    
    return items


def _extract_industry_filters(industry_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract normalized industry filters from the industry classifier result."""
    items = []
    for source_key, target_col in INDUSTRY_FILTER_MAPPING.items():
        col_data = industry_result.get(source_key)
        if not isinstance(col_data, dict):
            continue
        inclusion = col_data.get("include", [])
        exclusion = col_data.get("exclude", [])
        if inclusion or exclusion:
            items.append({
                "column_name": target_col,
                "inclusion": inclusion,
                "exclusion": exclusion,
                "reasoning": [],
            })
    return items


def _process_industry_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Handle the industry tool's result wrapper."""
    industry_results = result.get("result", [])
    items = []
    if isinstance(industry_results, list):
        for industry_result in industry_results:
            if isinstance(industry_result, dict):
                items.extend(_extract_industry_filters(industry_result))
    return items


def _process_single_result(res: Any) -> List[Dict[str, Any]]:
    """Process a single tool result item."""
    if isinstance(res, dict) and "error" in res:
        logger.warning(f"Tool error: {res['error']}")
        return []
        
    if isinstance(res, list):
        return res
    
    if isinstance(res, dict):
        if "column_name" in res:
            return [res]
        elif "matches" in res:
            return _process_matches(res)
        elif "result" in res:
            return _process_industry_result(res)
            
    return []


def log_json(data: Any) -> None:
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))


def global_combine_results_tool(tool_results: List[Any]) -> Dict[str, Any]:
    """Combine results from multiple tools into a single JSON response with default empty filters."""
    print("----------------------------------------")
    print("[TOOL:global_combine_results] INPUT:")
    log_json(tool_results)

    print("[TOOL:global_combine_results] PROCESS:")
    print("Combining results and applying defaults...")
    
    # Map to track combined items by column_name
    combined_map: Dict[str, Dict[str, Any]] = {}
    
    def merge_item(item: Dict[str, Any]) -> None:
        col = item.get("column_name")
        if not col:
            return
        
        if col not in combined_map:
            combined_map[col] = item
            return
            
        existing = combined_map[col]
        # Simple merge for list values (inclusion, exclusion, reasoning)
        for key in MERGE_LIST_KEYS:
            if key in item and isinstance(item[key], list):
                if key not in existing:
                    existing[key] = item[key]
                elif isinstance(existing[key], list):
                    # Combine lists and unique
                    existing[key] = list(dict.fromkeys(existing[key] + item[key]))
        
        # Overwrite non-list values (like operator)
        for k, v in item.items():
            if k not in ("column_name", *MERGE_LIST_KEYS):
                existing[k] = v
                
    # 1. Process all actual tool results
    for res in tool_results:
        items = _process_single_result(res)
        for item in items:
            if isinstance(item, dict):
                merge_item(item)
    
    # 2. Ensure all columns from ALL_FILTER_COLUMNS are present
    for col in ALL_FILTER_COLUMNS:
        if col not in combined_map:
            # Create a default item
            default_structure = copy.deepcopy(
                COLUMN_DEFAULTS.get(col, COLUMN_DEFAULTS["inclusion_exclusion_default"])
            )
            combined_map[col] = {
                "column_name": col,
                **default_structure
            }
            
    # 3. Handle mutual exclusivity (remove exclusion items from inclusion)
    for col, item in combined_map.items():
        if "inclusion" in item and "exclusion" in item:
            inc = item["inclusion"]
            exc = item["exclusion"]
            if isinstance(inc, list) and isinstance(exc, list):
                # Filter out anything natively present in the exclusion list
                item["inclusion"] = [x for x in inc if x not in exc]
    
    # 4. Final list (the order can be preserved from ALL_FILTER_COLUMNS if desired)
    final_items = []
    for col in ALL_FILTER_COLUMNS:
        if col in combined_map:
            final_items.append(combined_map[col])
            
    # Add any additional active columns returned by tools.
    for col, item in combined_map.items():
        if col not in ALL_FILTER_COLUMNS:
            final_items.append(item)

    result = {"combined_filters": final_items}
    
    print("[TOOL:global_combine_results] OUTPUT:")
    print(f"Combined {len(final_items)} filter columns.")
    
    return result
