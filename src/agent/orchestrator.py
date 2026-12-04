import asyncio
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from src.utils.llm import LLMClient

# Import tools
from src.tools.industry import global_classify_industry_tool
from src.tools.job_title import global_match_job_title_tool
from src.tools.company_size_rev import global_extract_company_size_rev_tool
from src.tools.location import global_extract_location_tool
from src.tools.company_info import global_extract_company_info_tool
from src.tools.marketing_touchpoint import global_extract_marketing_touchpoint_tool
from src.tools.signals import (
    global_extract_signals_tool,
    query_mentions_signal_catalog,
    query_requests_signal_filter,
)
from src.tools.contact import global_extract_contact_info_tool
from src.tools.combine import global_combine_results_tool
from src.tools.chat import generate_conversation_response

from src.utils.redis_handler import RedisHandler

load_dotenv()

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Orchestrator")


def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))


# Initialize LLM Client
client = LLMClient(observation_name="orchestrator_plan")

MODEL_NAME = os.getenv("LLMMODEL", "gpt-4.1-mini")
REQUEST_CACHE_VERSION = "industry_location_hierarchy_contactability_signals_v7"

# Initialize Services
redis_handler = RedisHandler()

TOOL_MAP = {
    "global_classify_industry": global_classify_industry_tool,
    # Keep old plans and clients working while the planner transitions to the industry name.
    "global_classify_subsector": global_classify_industry_tool,
    "global_match_job_title": global_match_job_title_tool,
    "global_extract_company_size_rev": global_extract_company_size_rev_tool,
    "global_extract_location": global_extract_location_tool,
    "global_extract_company_info": global_extract_company_info_tool,
    "global_extract_marketing_touchpoint": global_extract_marketing_touchpoint_tool,
    "global_extract_signals": global_extract_signals_tool,
    "global_extract_contact_info": global_extract_contact_info_tool
}

TOOL_ARG_KEYS = ("user_input", "query")

SYSTEM_PROMPT = """You are an Orchestrator for the InFynd Global Business Database.
Your goal is to analyze the user's query and generate a JSON execution plan for the appropriate tools. You must only generate the JSON response only, nothing else.

AVAILABLE TOOLS:
1. global_classify_industry(user_input: str): Classify company business activity into canonical company_sector and company_industry values, or industry_keyword when unmatched.
2. global_match_job_title(query: str, k: int=5): Find canonical job titles matching the query. Use this tool for any job title query.
3. global_extract_company_size_rev(user_input: str): Extract filters like company size and revenue/turnover of the company
4. global_extract_location(user_input: str): Extract location filters using AI_Location data. A country request returns country; a state request returns country and state; a city request returns country, state, and city. Supports office, HQ, and contact locations. Preserve contact wording when the user asks about contact locations.
5. global_extract_company_info(user_input: str): Extract company information which are company name, website, primary phone and primary email.
6. global_extract_marketing_touchpoint(user_input: str): Extract contactability filters (Company Emailable, Company Phoneable, Contact Emailable, Contact Phoneable).
7. global_extract_contact_info(user_input: str): Extract contact info filters (Full name, first name, last name, job title ).
8. global_extract_signals(user_input: str): Use only for explicit intent/signal/topic requests, not ordinary company industry/activity queries. A direct signal category request returns only intent_category; a topic or matching value returns its intent_topic and parent intent_category.

RULES:
1. Analyze the query and identify which tools are needed.
2. Output ONLY a valid JSON object with a "plan" key containing a list of tool definitions.
3. Do NOT output any conversational text, markdown formatting, or explanations. ONLY the JSON.
4. **CRITICAL**: If the user asks for people by role or job title (e.g. "AI Engineer", "CEO", "VP Sales"), YOU MUST CALL `global_match_job_title`, including when phrased as "contacts who are AI Engineers". Do not call it for company business activities or trades such as plumbing companies unless the user is asking for contacts who hold those roles.
5. If the user provides any conversational type prompt, avoid responding to it conversationaly. only see if it is related to company and people filters and call the neccessary tools.
6. When passing the arguments to the tools. Based on the history , provide a simplified argument for the tool to process correctly. Make sure to provide a more contextual input for these tools to work and do not miss any input from the user
7. When user mentions any negative requirement like to avoid or to exclude any filters, make sure to convey that in the tool input as well. For example if user says "exclude London" then pass "exclude London" as input to the tool.
8. If the user provides an input related to a filter but with no proper value to it, then do not call the tool.
9. When extracting a user query, if by chance the user makes a typing mistake, correct it and pass the corrected value to the tool.
10. When calling `global_extract_location`, if the user input contains 'contact', 'contacts', 'people', or 'person', you MUST include those words in the user_input argument. For example, if user says "contacts based in New York", pass "contacts based in New York" not just "New York".
11. For follow-up location refinements, preserve the user's narrowing intent instead of re-adding the previous broad location. If the previous query was "companies in UK" and the user says "I want only those in Wales", call `global_extract_location` with "only Wales" or "only those in Wales", NOT "Wales UK". Do the same for England, Scotland, Wales, and Northern Ireland.
12. Call `global_extract_signals` only when the user explicitly asks about intent, signals, topics, trends, interest, research, or demand. Do not use it for a plain company activity request such as "Artificial Intelligence companies"; use the industry classifier for that.
JSON FORMAT:
{
  "plan": [
    {
      "tool": "tool_name",
      "arguments": {
        "arg_name": "arg_value"
      }
    }
  ]
}

Example 1:
User: "plumbing companies in london with >1M revenue"
Output:
{
  "plan": [
    {
      "tool": "global_classify_industry",
      "arguments": { "user_input": "plumbing companies" }
    },
    {
      "tool": "global_extract_location",
      "arguments": { "user_input": "london" }
    },
    {
      "tool": "global_extract_company_size_rev",
      "arguments": { "user_input": ">1M revenue" }
    }
  ]
}

Example 2:
User: "I dont want AI engineers from automotive sector companies. Only 1 contact per company"
Output:
{
  "plan": [
    {
      "tool": "global_classify_industry",
      "arguments": { "user_input": "exclude automotive sector"}
    },
    {
      "tool": "global_match_job_title",
      "arguments": { "query": "exclude AI Engineer"}
    },
    {
      "tool": "global_extract_marketing_touchpoint",
      "arguments": { "user_input": "Only 1 contact per company" }
    }
  ]
}

Example 3:
User: "remove manchester and add london"
Output:
{
  "plan": [
    {
      "tool": "global_extract_location",
      "arguments": { "user_input": "remove manchester and add london" }
    }
  ]
}

Example 4:
Previous user query: "companies in UK"
User: "I want only those in Wales"
Output:
{
  "plan": [
    {
      "tool": "global_extract_location",
      "arguments": { "user_input": "only those in Wales" }
    }
  ]
}

Example 5:
User: "give me marketable contacts only"
Output:
{
  "plan": [
    {
      "tool": "global_extract_marketing_touchpoint",
      "arguments": { "user_input": "give me marketable contacts only" }
    }
  ]
}

Example 6:
User: "Find Artificial Intelligence companies"
Output:
{
  "plan": [
    {
      "tool": "global_classify_industry",
      "arguments": { "user_input": "Artificial Intelligence companies" }
    }
  ]
}

Example 7:
User: "Show companies with intent category Artificial Intelligence"
Output:
{
  "plan": [
    {
      "tool": "global_extract_signals",
      "arguments": { "user_input": "Show companies with intent category Artificial Intelligence" }
    }
  ]
}

Example 8:
User: "Show companies researching retrieval augmented generation"
Output:
{
  "plan": [
    {
      "tool": "global_extract_signals",
      "arguments": { "user_input": "Show companies researching retrieval augmented generation" }
    }
  ]
}

Example 6:
User: "janitorial services"
Output:
{
  "plan": [
    {
      "tool": "global_classify_industry",
      "arguments": { "user_input": "janitorial services" }
    }
  ]
}

"""


class Orchestrator:
    def _get_last_turn_history_str(self, chat_history: List[Dict[str, Any]]) -> str:
        """Serialize only the latest turn for conversation-context minimization."""
        if not chat_history:
            return ""

        last_turn = chat_history[-1] if isinstance(chat_history[-1], dict) else {}
        last_user_input = last_turn.get("user_input", "")
        last_ai_output = last_turn.get("ai_output", "")

        if not last_user_input and not last_ai_output:
            return ""

        return json.dumps([{
            "user_input": last_user_input,
            "ai_output": last_ai_output
        }])

    async def _get_llm_plan(self, user_input: str, chat_history: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        """Generate and parse the execution plan from LLM."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        if chat_history:
            for turn in chat_history:
                if "user_input" in turn:
                    messages.append({"role": "user", "content": turn["user_input"]})

        messages.append({"role": "user", "content": user_input})

        try:
            llm_response = await client.complete(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.0
            )
        except Exception:
            logger.exception("Planner request failed; inferring filter tools from explicit query cues")
            return self._infer_plan(user_input)
        
        content = ""
        if isinstance(llm_response, dict):
            content = llm_response.get("content", "")
        else:
            content = str(llm_response)

        try:
            clean_content = content.replace("```json", "").replace("```", "").strip()
            if clean_content:
                plan_data = json.loads(clean_content)
                plan = plan_data.get("plan", [])
                if isinstance(plan, list) and plan:
                    inferred = self._infer_plan(user_input)
                    if not query_requests_signal_filter(user_input):
                        plan = [
                            item for item in plan
                            if not isinstance(item, dict) or item.get("tool") != "global_extract_signals"
                        ]
                        planned_tools = {item.get("tool") for item in plan if isinstance(item, dict)}
                    inferred_by_tool = {item["tool"]: item for item in inferred}
                    planned_tools = {item.get("tool") for item in plan if isinstance(item, dict)}
                    # Keep full user wording for tools that depend on explicit
                    # scope or canonical values (HQ/contact and contactability).
                    for item in plan:
                        if not isinstance(item, dict) or item.get("tool") not in {
                            "global_extract_location", "global_extract_marketing_touchpoint",
                            "global_match_job_title", "global_extract_signals",
                        }:
                            continue
                        inferred_item = inferred_by_tool.get(item["tool"])
                        if inferred_item:
                            item["arguments"] = inferred_item["arguments"]
                    for item in inferred:
                        if item["tool"] not in planned_tools:
                            plan.append(item)
                    return plan
        except json.JSONDecodeError:
            logger.error(f"Failed to parse LLM JSON plan: {content}")
        
        return self._infer_plan(user_input)

    @staticmethod
    def _infer_plan(user_input: str) -> List[Dict[str, Any]]:
        """Route explicit filter cues when the planner omits or cannot parse a plan."""
        query = user_input.strip()
        lower = query.casefold()
        plan: List[Dict[str, Any]] = []

        def add(tool: str, arg: str = "user_input") -> None:
            plan.append({"tool": tool, "arguments": {arg: query}})

        location_cue = bool(re.search(r"\b(in|based in|located in|headquartered|headquarters|postcode|postal code|zip code)\b", lower))
        if location_cue:
            from src.global_data.AI_Location.location_classifier import LOCATION_RECORDS
            names = {str(row.get(field, "")) for row in LOCATION_RECORDS for field in ("country", "state", "city")}
            if re.search(r"\b(?:postcode|postal\s+code|zip\s+code)\b", lower) or any(
                name and re.search(rf"\b{re.escape(name.casefold())}\b", lower) for name in names
            ):
                add("global_extract_location")

        if re.search(r"\b(?:emailable|phoneable)\b", lower):
            add("global_extract_marketing_touchpoint")
        if re.search(r"\b(?:named|contact details of|find\s+[A-Z][a-z]+\s+[A-Z][a-z]+)\b", query):
            add("global_extract_contact_info")
        if re.search(r"\b(?:@|domain|website|web site|primary phone|company email|company type|private limited)\b", lower):
            add("global_extract_company_info")
        if re.search(r"\b(?:employees?|revenue|turnover)\b", lower):
            add("global_extract_company_size_rev")
        signal_intent_query = query_requests_signal_filter(query)
        if signal_intent_query:
            add("global_extract_signals")
        if re.search(r"\b(?:ceo|cto|cfo|chief|president|vice president|\bvp\b|director|manager|senior|junior|engineer|operations contacts?)\b", lower):
            add("global_match_job_title", "query")
        if re.search(r"\b(?:industry|industries|sector|sectors|speciali[sz]ing|food\s*(?:and|&)\s*beverages?)\b", lower) and not re.search(
            r"\b(?:contact|contacts|people|person)\b", lower
        ):
            add("global_classify_industry")
        elif not signal_intent_query and query_mentions_signal_catalog(query) and re.search(
            r"\b(?:companies|businesses|firms|vendors|providers|suppliers)\b", lower
        ):
            add("global_classify_industry")
        return plan

    async def _execute_single_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> Any:
        """Execute a single tool with caching."""
        tool_func = TOOL_MAP.get(tool_name)
        if not tool_func:
            logger.warning(f"Unknown tool in plan: {tool_name}")
            return None

        cache_args = dict(tool_args)
        if tool_name in {"global_classify_industry", "global_classify_subsector"}:
            cache_args["_cache_version"] = "industry_classifier_sector_catalog_v4"
        elif tool_name == "global_extract_marketing_touchpoint":
            cache_args["_cache_version"] = "contactability_v3"
        elif tool_name == "global_extract_signals":
            cache_args["_cache_version"] = "intent_signals_cleaned_catalog_v1"
        elif tool_name == "global_extract_location":
            cache_args["_cache_version"] = "location_hierarchy_v3"
        elif tool_name == "global_match_job_title":
            cache_args["_cache_version"] = "jobtitle_suggester_v2"

        tool_key = redis_handler.generate_tool_key(tool_name, cache_args)
        cached_res = await redis_handler.get_cache(tool_key)
        if cached_res:
            logger.info(f"Tool Cache HIT: {tool_key}")
            return cached_res
        
        logger.info(f"Tool Cache MISS: {tool_key} - Executing...")
        
        for arg_key in TOOL_ARG_KEYS:
            if arg_key in tool_args:
                res = await tool_func(tool_args[arg_key])
                break
        else:
            val = next(iter(tool_args.values())) if tool_args else ""
            res = await tool_func(str(val))
        
        # Empty and error fallbacks can indicate a provider outage; don't cache them.
        if res and not (isinstance(res, dict) and res.get("error")):
            await redis_handler.set_cache(tool_key, res)
        return res

    async def _execute_plan(self, tool_plan: List[Dict[str, Any]]) -> List[Any]:
        """Execute the list of tools concurrently."""
        if not tool_plan:
            logger.info("No tools in execution plan")
            return []

        logger.info(f"Orchestrator execution plan: {len(tool_plan)} tools")
        tasks = [
            self._execute_single_tool(item.get("tool"), item.get("arguments", {}))
            for item in tool_plan
        ]
        
        collected_results = []
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for res in results:
            if isinstance(res, Exception):
                logger.error(f"Tool execution failed: {res}")
            elif res is not None:
                collected_results.append(res)
                
        return collected_results

    async def _create_response(
        self,
        user_input: str,
        chat_history: List[Dict[str, Any]],
        collected_results: List[Any],
        include_conversation_response: bool = True
    ) -> Dict[str, Any]:
        """Combine results and generate final response."""
        combined = global_combine_results_tool(collected_results)
        final_filters = combined.get("combined_filters", [])

        if not include_conversation_response:
            return {
                "conversation_response": [],
                "filter_response": final_filters
            }
        
        history_str = self._get_last_turn_history_str(chat_history)
        conv_response = await generate_conversation_response(
            history=history_str,
            current_input=user_input,
            filter_results=final_filters
        )
        
        if isinstance(conv_response, dict):
            conv_response = [conv_response]
        elif not isinstance(conv_response, list):
            conv_response = [{"content1": str(conv_response), "followUpQuestion": ""}]

        return {
            "conversation_response": conv_response,
            "filter_response": final_filters
        }

    async def process_query(
        self,
        user_input: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        include_conversation_response: bool = True
    ) -> Dict[str, Any]:
        """
        Process the user query using LLM JSON Planning and Tools with Caching.
        """
        chat_history = chat_history or []

        print("========================================")
        print("[ORCHESTRATOR] START")
        print("[ORCHESTRATOR] USER INPUT:")
        print(user_input)

        # --- Level 1: Request Cache ---
        req_key_base = redis_handler.generate_request_key(user_input, chat_history)
        req_key = f"{req_key_base}:conv:{int(include_conversation_response)}:{REQUEST_CACHE_VERSION}"
        cached_response = await redis_handler.get_cache(req_key)
        if cached_response:
            logger.info(f"Request Cache HIT: {req_key}")
            print("========================================")
            print("[ORCHESTRATOR] FINAL OUTPUT (CACHED):")
            log_json(cached_response)
            print("========================================")
            return cached_response
        
        logger.info(f"Request Cache MISS: {req_key}")

        # 1. Get JSON Plan from LLM
        tool_plan = await self._get_llm_plan(user_input, chat_history)
        
        print("[ORCHESTRATOR] DECISION:")
        log_json({
            "intent": "analyze_user_query",
            "selected_tools": [t.get("tool") for t in tool_plan]
        })

        # 2. Execute Tool Plan
        collected_results = await self._execute_plan(tool_plan)

        # Contactability is intentionally strict: use only canonical values
        # the user named explicitly, regardless of planner or tool output.
        explicit_contactability = [
            value for value in (
                "Company Emailable", "Company Phoneable", "Contact Emailable", "Contact Phoneable"
            ) if value.casefold() in user_input.casefold()
        ]
        for index, result in enumerate(collected_results):
            if isinstance(result, list):
                collected_results[index] = [
                    item for item in result
                    if not (isinstance(item, dict) and item.get("column_name") == "contactability")
                ]
            elif isinstance(result, dict) and result.get("column_name") == "contactability":
                collected_results[index] = None
        if explicit_contactability:
            operator = "OR" if " or " in user_input.casefold() else "AND"
            collected_results.append([{
                "column_name": "contactability",
                "inclusion": explicit_contactability,
                "operator": operator,
                "reasoning": [],
            }])
        
        # 3. Generate Final Response
        final_response = await self._create_response(
            user_input,
            chat_history,
            collected_results,
            include_conversation_response=include_conversation_response
        )
        
        # Cache the final response
        await redis_handler.set_cache(req_key, final_response)
        
        print("========================================")
        print("[ORCHESTRATOR] FINAL OUTPUT:")
        log_json(final_response)
        print("========================================")

        return final_response

orchestrator = Orchestrator()
