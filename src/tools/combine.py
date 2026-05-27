import copy
import json
import logging
import re
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

SUPPRESSED_FILTER_COLUMNS = {"HighLevelSicCode", "UKSIC07Code_2"}

# Default filter structures for all potential columns (Ensures consistent output for conversational agent)
COLUMN_DEFAULTS = {
    "marketable": {"inclusion": [], "operator": "AND", "reasoning": []},
    "noOfContacts": {"inclusion": [], "reasoning": []},
    "hiring_is_senior": {"inclusion": [], "reasoning": []},
    "funding_date": {"inclusion": {"startDate": None, "endDate": None}, "reasoning": []},
    "inclusion_exclusion_default": {"inclusion": [], "exclusion": [], "reasoning": []}
}

ALL_FILTER_COLUMNS = [
    "office_country", "office_city", "office_postcode", "office_location_type", "hq_country",
    "contact_country", "contact_state", "contact_city",
    "company_employee_range", "company_revenue_range",
    "domain_name", "company_primary_phone", "company_primary_email",
    "funding_amount_range", "funding_date", "funding_rounds", "funding_type",
    "contact_full_name", "contact_job_title", "contact_job_function", "contact_job_level",
    "marketable", "noOfContacts",
    "hiring_is_senior", "intent_score_range", "intent_category",
    "company_sector", "company_industry", "company_sub_industry", "company_sic_label"
]

JOB_FILTER_COLUMNS = ("contact_job_title", "contact_job_function", "contact_job_level")
SUBSECTOR_KEY_MAPPING = {
    "company_sector": "company_sector",
    "sectors": "company_sector",
    "company_industry": "company_industry",
    "industries": "company_industry",
    "company_sub_industry": "company_sub_industry",
    "company_sub_sector": "company_sub_industry",
    "sub_industry": "company_sub_industry",
    "UKSIC07Code": "company_sic_label"
}
MERGE_LIST_KEYS = ("inclusion", "exclusion", "reasoning")
SIC_CODE_PREFIX_PATTERN = re.compile(r"^\s*\d{2,5}\s*[-–:]\s*")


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
                    "inclusion": list(set(inc)),
                    "exclusion": list(set(exc)),
                    "reasoning": raw[col_key].get("reasoning", [])
                })
    
    # Fallback: if no raw response, use legacy matches/excluded format
    if not items:
        matches = res.get("matches", [])
        excluded = res.get("excluded", [])
        titles = []
        for m in matches:
            if m.get("title"): 
                titles.append(m.get("title"))
            if m.get("aliases"): 
                titles.extend(m.get("aliases"))
        if titles or excluded:
            items.append({
                "column_name": "contact_job_title",
                "inclusion": list(set(titles)),
                "exclusion": list(set(excluded)),
                "reasoning": []  # Job title matcher reasoning is currently handled via raw output if available
            })
    
    return items


def _extract_subsector_filters(sub_item: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract filters from subsector items."""
    items = []
    
    for old_key, target_col in SUBSECTOR_KEY_MAPPING.items():
        if old_key in SUPPRESSED_FILTER_COLUMNS:
            continue
        if old_key in sub_item:
            col_data = sub_item[old_key]
            if isinstance(col_data, dict):
                inc = col_data.get("include", [])
                exc = col_data.get("exclude", [])
                reasoning = col_data.get("reasoning", [])
                if target_col == "company_sic_label":
                    inc = _strip_sic_codes_from_values(inc)
                    exc = _strip_sic_codes_from_values(exc)
                if inc or exc or reasoning:
                    items.append({
                        "column_name": target_col,
                        "inclusion": inc,
                        "exclusion": exc,
                        "reasoning": reasoning
                    })
    return items


def _strip_sic_codes_from_values(values: Any) -> Any:
    """Keep SIC descriptions only, removing leading numeric code prefixes."""
    if not isinstance(values, list):
        return values

    cleaned_values = []
    for value in values:
        if isinstance(value, str):
            cleaned_values.append(SIC_CODE_PREFIX_PATTERN.sub("", value).strip())
        else:
            cleaned_values.append(value)
    return cleaned_values


def _process_subsector_result(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Handle Subsector wrapper output."""
    sub_res_list = res.get("result", [])
    items = []
    if isinstance(sub_res_list, list):
        for sub_item in sub_res_list:
            items.extend(_extract_subsector_filters(sub_item))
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
            return _process_subsector_result(res)
            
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
                    existing[key] = list(set(existing[key] + item[key]))
        
        # Overwrite non-list values (like operator)
        for k, v in item.items():
            if k not in ("column_name", *MERGE_LIST_KEYS):
                existing[k] = v
                
    # 1. Process all actual tool results
    for res in tool_results:
        items = _process_single_result(res)
        for item in items:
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
            
    # Add any columns that might not be in ALL_FILTER_COLUMNS but were returned by tools
    for col, item in combined_map.items():
        if col not in ALL_FILTER_COLUMNS and col not in SUPPRESSED_FILTER_COLUMNS:
            final_items.append(item)

    result = {"combined_filters": final_items}
    
    print("[TOOL:global_combine_results] OUTPUT:")
    print(f"Combined {len(final_items)} filter columns.")
    
    return result
