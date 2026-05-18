from typing import Any, Dict, List


def _code_result(code: str, data: Dict[str, Any], match: str = "primary") -> Dict[str, str]:
    return {
        "code": code,
        "description": data.get("description", ""),
        "match": match,
        "specificity": data.get("specificity", "specific")
    }


def _sort_results(results: List[Dict[str, str]]) -> List[Dict[str, str]]:
    results.sort(key=lambda x: (x["specificity"] == "generic", x["code"]))
    return results


def get_codes_for_subindustry(subindustry: str, inverted_index: Dict[str, Any], include_secondary: bool = False) -> List[Dict[str, str]]:
    results = []
    
    for code, data in inverted_index.items():
        if subindustry in data.get("primary_subindustries", []):
            results.append(_code_result(code, data))
        elif include_secondary and subindustry in data.get("secondary_subindustries", []):
            results.append(_code_result(code, data, match="secondary"))
            
    return _sort_results(results)


def get_codes_for_industry(industry: str, inverted_index: Dict[str, Any]) -> List[Dict[str, str]]:
    results = []
    
    for code, data in inverted_index.items():
        if industry in data.get("industries", []):
            results.append(_code_result(code, data))
            
    return _sort_results(results)


def get_codes_for_sector(sector: str, inverted_index: Dict[str, Any]) -> List[Dict[str, str]]:
    results = []
    
    for code, data in inverted_index.items():
        if sector in data.get("sectors", []):
            results.append(_code_result(code, data))
            
    return _sort_results(results)
