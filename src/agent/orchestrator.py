import asyncio
import json
import logging
import os
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from jinja2 import Template
from langfuse import observe

from src.utils import LLMClient, RedisHandler
from src.tools import (
    generate_conversation_response,
    global_classify_industry_tool,
    global_combine_results_tool,
    global_extract_company_info_tool,
    global_extract_company_size_tool,
    global_extract_company_revenue_tool,
    global_extract_contact_info_tool,
    global_extract_location_tool,
    global_extract_contactability_tool,
    global_extract_products_services_tool,
    global_extract_signals_tool,
    global_extract_sic_code_tool,
    global_match_job_title_tool,
)

load_dotenv()

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Orchestrator")
CACHE_USAGE_CONTEXT: ContextVar[Optional[List[str]]] = ContextVar(
    "redis_cache_usage", default=None
)


def _record_cache_usage(entry: str) -> None:
    usage = CACHE_USAGE_CONTEXT.get()
    if usage is not None:
        usage.append(entry)


def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))


# Initialize LLM Client
client = LLMClient(observation_name="global_chat_tool_planner")

MODEL_NAME = os.getenv("OPENAI_LLM_MODEL", "gpt-4.1-mini")
REQUEST_CACHE_VERSION = "v7_model_only_extraction"

# Initialize Services
redis_handler = RedisHandler()

TOOL_MAP = {
    "global_classify_industry": global_classify_industry_tool,
    "global_match_job_title": global_match_job_title_tool,
    "global_extract_company_size": global_extract_company_size_tool,
    "global_extract_company_revenue": global_extract_company_revenue_tool,
    "global_extract_location": global_extract_location_tool,
    "global_extract_company_info": global_extract_company_info_tool,
    "global_extract_products_services": global_extract_products_services_tool,
    "global_extract_contactability": global_extract_contactability_tool,
    "global_extract_signals": global_extract_signals_tool,
    "global_extract_contact_info": global_extract_contact_info_tool,
    "global_extract_sic_code": global_extract_sic_code_tool,
}

TOOL_ARG_KEYS = ("user_input", "query")
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "orchestrator_prompt.jinja2"


def _render_system_prompt() -> str:
    """Load and render the orchestrator tool-planning prompt."""
    return Template(
        PROMPT_PATH.read_text(encoding="utf-8"),
        keep_trailing_newline=True,
    ).render()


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
        """Ask the LLM to select tools and validate only the returned plan structure."""
        messages = [{"role": "system", "content": _render_system_prompt()}]
        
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
            logger.exception("Planner request failed; no tools will be executed")
            return []
        
        content = ""
        if isinstance(llm_response, dict):
            content = llm_response.get("content", "")
        else:
            content = str(llm_response)

        clean_content = content.replace("```json", "").replace("```", "").strip()
        try:
            plan_data = json.loads(clean_content)
        except json.JSONDecodeError:
            logger.error("Planner returned invalid JSON: %s", content)
            return []

        if not isinstance(plan_data, dict) or not isinstance(plan_data.get("plan"), list):
            logger.error("Planner response must contain a plan array: %s", content)
            return []

        # This is structural validation only; the LLM is the sole tool selector.
        plan: List[Dict[str, Any]] = []
        seen_tools = set()
        for item in plan_data["plan"]:
            if not isinstance(item, dict):
                continue
            tool_name = item.get("tool")
            if tool_name not in TOOL_MAP or tool_name in seen_tools:
                continue
            expected_arg = "query" if tool_name == "global_match_job_title" else "user_input"
            arguments = item.get("arguments")
            argument = arguments.get(expected_arg) if isinstance(arguments, dict) else None
            if not isinstance(argument, str) or not argument.strip():
                argument = user_input
            plan.append({"tool": tool_name, "arguments": {expected_arg: argument}})
            seen_tools.add(tool_name)
        return plan

    async def _execute_single_tool(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        cache_alias_inputs: Optional[List[str]] = None,
    ) -> Any:
        """Execute a single tool with caching."""
        tool_func = TOOL_MAP.get(tool_name)
        if not tool_func:
            logger.warning(f"Unknown tool in plan: {tool_name}")
            return None

        cache_args = dict(tool_args)
        if tool_name == "global_classify_industry":
            cache_args["_cache_version"] = "industry_classifier_prompt_v7"
        elif tool_name == "global_extract_contactability":
            cache_args["_cache_version"] = "contactability_prompt_v11"
        elif tool_name == "global_extract_signals":
            cache_args["_cache_version"] = "intent_signals_prompt_v2"
        elif tool_name == "global_extract_location":
            cache_args["_cache_version"] = "location_primary_city_prompt_v17"
        elif tool_name == "global_match_job_title":
            cache_args["_cache_version"] = "jobtitle_suggester_prompt_v6"
        elif tool_name == "global_extract_company_size":
            cache_args["_cache_version"] = "company_size_prompt_v1"
        elif tool_name == "global_extract_company_revenue":
            cache_args["_cache_version"] = "company_revenue_prompt_v1"
        elif tool_name == "global_extract_company_info":
            cache_args["_cache_version"] = "company_info_prompt_v4"
        elif tool_name == "global_extract_contact_info":
            cache_args["_cache_version"] = "contact_name_prompt_v3"
        elif tool_name == "global_extract_products_services":
            cache_args["_cache_version"] = "products_services_prompt_v1"
        elif tool_name == "global_extract_sic_code":
            cache_args["_cache_version"] = "sic_code_catalog_v4"

        tool_key = redis_handler.generate_tool_key(tool_name, cache_args)
        cache_keys = [tool_key]
        input_arg = next((key for key in TOOL_ARG_KEYS if key in tool_args), None)
        if input_arg is None:
            input_arg = "query" if tool_name == "global_match_job_title" else "user_input"
        # Contactability depends on the target resolved from the conversation.
        if tool_name == "global_extract_contactability":
            cache_alias_inputs = None
        for alias_input in cache_alias_inputs or []:
            if not isinstance(alias_input, str) or not alias_input.strip():
                continue
            alias_args = dict(cache_args)
            alias_args[input_arg] = alias_input
            alias_key = redis_handler.generate_tool_key(tool_name, alias_args)
            if alias_key not in cache_keys:
                cache_keys.append(alias_key)

        for cache_key in cache_keys:
            cached_res = await redis_handler.get_cache(cache_key)
            if cached_res is not None:
                logger.info(
                    "Tool Cache HIT%s: %s",
                    " via shared chat input" if cache_key != tool_key else "",
                    cache_key,
                )
                _record_cache_usage(
                    f"{tool_name}=HIT"
                    + (" (shared chat input)" if cache_key != tool_key else "")
                )
                if cache_key != tool_key:
                    await redis_handler.set_cache(tool_key, cached_res)
                return cached_res
        
        logger.info(f"Tool Cache MISS: {tool_key} - Executing...")
        _record_cache_usage(f"{tool_name}=MISS")
        
        for arg_key in TOOL_ARG_KEYS:
            if arg_key in tool_args:
                res = await tool_func(tool_args[arg_key])
                break
        else:
            val = next(iter(tool_args.values())) if tool_args else ""
            res = await tool_func(str(val))
        
        # Empty and error fallbacks can indicate a provider outage; don't cache them.
        if res is not None and not (isinstance(res, dict) and res.get("error")):
            for cache_key in cache_keys:
                await redis_handler.set_cache(cache_key, res)
        return res

    @observe(name="orchestrator.execute_tool", as_type="span")
    async def execute_tool(self, tool_name: str, user_input: str) -> Any:
        """Execute one named tool through the orchestrator for a dedicated API route."""
        arg_name = "query" if tool_name == "global_match_job_title" else "user_input"
        return await self._execute_single_tool(tool_name, {arg_name: user_input})

    @observe(name="orchestrator.conversation_response", as_type="span")
    async def create_conversation_response(
        self,
        history: str,
        current_input: str,
        filter_results: Any,
    ) -> Any:
        """Generate the client-facing response through the orchestrator."""
        cache_key = redis_handler.generate_tool_key(
            "generate_conversation_response",
            {
                "history": history,
                "current_input": current_input,
                "filter_results": filter_results,
                "_cache_version": "conversation_response_prompt_v1",
            },
        )
        cached_response = await redis_handler.get_cache(cache_key)
        if cached_response is not None:
            logger.info("Conversation response cache HIT: %s", cache_key)
            _record_cache_usage("conversation_response=HIT")
            return cached_response

        logger.info("Conversation response cache MISS: %s", cache_key)
        _record_cache_usage("conversation_response=MISS")
        response = await generate_conversation_response(
            history=history,
            current_input=current_input,
            filter_results=filter_results,
        )
        if response is not None and not (isinstance(response, dict) and response.get("error")):
            await redis_handler.set_cache(cache_key, response)
        return response

    async def _execute_plan(
        self,
        tool_plan: List[Dict[str, Any]],
        original_user_input: Optional[str] = None,
    ) -> List[Any]:
        """Execute the list of tools concurrently."""
        if not tool_plan:
            logger.info("No tools in execution plan")
            return []

        logger.info(f"Orchestrator execution plan: {len(tool_plan)} tools")
        tasks = [
            self._execute_single_tool(
                item.get("tool"),
                item.get("arguments", {}),
                cache_alias_inputs=[original_user_input] if original_user_input else None,
            )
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
        conv_response = await self.create_conversation_response(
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

    @observe(name="orchestrator.process_query", as_type="span")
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
            _record_cache_usage("request=HIT (planner and tools skipped)")
            print("========================================")
            print("[ORCHESTRATOR] FINAL OUTPUT (CACHED):")
            log_json(cached_response)
            print("========================================")
            return cached_response
        
        logger.info(f"Request Cache MISS: {req_key}")
        _record_cache_usage("request=MISS")

        # 1. Get JSON Plan from LLM
        tool_plan = await self._get_llm_plan(user_input, chat_history)
        
        print("[ORCHESTRATOR] DECISION:")
        log_json({
            "intent": "analyze_user_query",
            "selected_tools": [t.get("tool") for t in tool_plan]
        })

        # 2. Execute Tool Plan
        collected_results = await self._execute_plan(
            tool_plan,
            original_user_input=user_input,
        )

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
