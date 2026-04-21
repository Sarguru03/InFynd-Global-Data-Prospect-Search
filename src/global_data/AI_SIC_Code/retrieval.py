from typing import Dict, Any, List

def get_codes_for_subindustry(subindustry: str, inverted_index: Dict[str, Any], include_secondary: bool = False) -> List[Dict[str, str]]:
    results = []
    
    for code, data in inverted_index.items():
        if subindustry in data.get("primary_subindustries", []):
            results.append({
                "code": code,
                "description": data.get("description", ""),
                "match": "primary",
                "specificity": data.get("specificity", "specific")
            })
        elif include_secondary and subindustry in data.get("secondary_subindustries", []):
            results.append({
                "code": code,
                "description": data.get("description", ""),
                "match": "secondary",
                "specificity": data.get("specificity", "specific")
            })
            
    # Prioritize specific codes over generic ones
    results.sort(key=lambda x: (x["specificity"] == "generic", x["code"]))
    return results

def get_codes_for_industry(industry: str, inverted_index: Dict[str, Any]) -> List[Dict[str, str]]:
    results = []
    
    for code, data in inverted_index.items():
        if industry in data.get("industries", []):
            results.append({
                "code": code,
                "description": data.get("description", ""),
                "match": "primary",
                "specificity": data.get("specificity", "specific")
            })
            
    # Prioritize specific codes over generic ones
    results.sort(key=lambda x: (x["specificity"] == "generic", x["code"]))
    return results

def get_codes_for_sector(sector: str, inverted_index: Dict[str, Any]) -> List[Dict[str, str]]:
    results = []
    
    for code, data in inverted_index.items():
        if sector in data.get("sectors", []):
            # Include both specific and generic codes
            results.append({
                "code": code,
                "description": data.get("description", ""),
                "match": "primary",
                "specificity": data.get("specificity", "specific")
            })
            
    results.sort(key=lambda x: (x["specificity"] == "generic", x["code"]))
    return results
