import logging
import importlib.util
from pathlib import Path

logger = logging.getLogger(__name__)

JOB_TITLE_MATCHER_AVAILABLE = False
job_title_matcher = None
build_job_title_response = None

def _load_matcher():
    global JOB_TITLE_MATCHER_AVAILABLE, job_title_matcher, build_job_title_response
    
    if JOB_TITLE_MATCHER_AVAILABLE:
        return

    try:
        # Resolving path relative to this file: src/tools/job_title.py -> src/global_data/AI_Jobtitle/
        matcher_path = Path(__file__).resolve().parents[1] / "global_data" / "AI_Jobtitle" / "faiss_jobtitle_matcher.py"
        
        if matcher_path.exists():
            spec = importlib.util.spec_from_file_location("global_data_job_title_matcher", matcher_path)
            module = importlib.util.module_from_spec(spec)
            if spec.loader is not None:
                spec.loader.exec_module(module)
                job_title_matcher = getattr(module, "matcher", None)
                build_job_title_response = getattr(module, "build_job_title_response", None)
                if job_title_matcher and build_job_title_response:
                    JOB_TITLE_MATCHER_AVAILABLE = True
                    logger.info("Job title matcher loaded successfully")
                else:
                    logger.warning("Job title matcher module loaded but matcher objects missing")
            else:
                logger.error("Failed to load job title matcher: missing loader")
        else:
            logger.warning(f"Job title matcher not found at {matcher_path}")
            
    except Exception as e:
        logger.error(f"Failed to load job title matcher: {e}", exc_info=True)

import json

def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))

async def global_match_job_title_tool(query: str):
    """Match job titles."""
    print("----------------------------------------")
    print("[TOOL:global_match_job_title] 🛠 INPUT:")
    print(query)

    print("[TOOL:global_match_job_title] PROCESS:")
    print("Executing business logic...")

    _load_matcher()
    
    if not JOB_TITLE_MATCHER_AVAILABLE:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print("Job title matcher not available")
        return {"error": "Job title matcher not available"}
        
    try:
        response = await build_job_title_response(job_title_matcher, query)
        
        # Extract matches for compatibility with combine tool
        matches = []
        excluded = []
        if "contact_job_title" in response:
            included = response["contact_job_title"].get("include", [])
            # Convert list of strings to list of match objects
            matches = [{"title": t} for t in included]
            excluded = response["contact_job_title"].get("exclude", [])
            
        result = {"matches": matches, "excluded": excluded, "raw": response}
        
        print("[TOOL:global_match_job_title] OUTPUT:")
        log_json(result)
        
        return result
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"Job title matching failed: {e}")
        return {"error": str(e)}
