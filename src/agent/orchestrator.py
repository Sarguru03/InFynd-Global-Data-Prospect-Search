import os
import json
import logging
from typing import Dict, Any, List
from src.utils.llm import LLMClient
from dotenv import load_dotenv
import asyncio

# Import tools
from src.tools.subsector import global_classify_subsector_tool
from src.tools.sic_code import global_classify_sic_code_tool
from src.tools.job_title import global_match_job_title_tool
from src.tools.company_size_rev import global_extract_company_size_rev_tool
from src.tools.funding import global_extract_funding_tool
from src.tools.location import global_extract_location_tool
from src.tools.company_info import global_extract_company_info_tool
from src.tools.marketing_touchpoint import global_extract_marketing_touchpoint_tool
from src.tools.contact import global_extract_contact_info_tool
from src.tools.combine import global_combine_results_tool
from src.tools.chat import generate_conversation_response
from src.tools.signals import global_extract_signals_tool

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

# Initialize Services
redis_handler = RedisHandler()

# Define Tools Schema for OpenAI
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "global_classify_subsector",
            "description": "Classify the BUSINESS ACTIVITY (e.g. 'plumbing', 'software') into Global sectors. Do NOT use this for location or size.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The business activity description."}
                },
                "required": ["user_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_match_job_title",
            "description": "Find canonical job titles matching the query. Use this tool for any job title query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Job title query."},
                    "k": {"type": "integer", "default": 5}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_extract_company_size_rev",
            "description": "Extract filters like company size and revenue/turnover of the company",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The employee size  or revenue turnover string."}
                },
                "required": ["user_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_extract_funding",
            "description": "Extract funding filters [funding_amount, funding_type, funding_date, funding_rounds]",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The funding string."}
                },
                "required": ["user_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_extract_location",
            "description": "Extract location information which are Country, City, Postcode, location_type(single site, branch, HQ), hq_country, contact_country, contact_state, contact_city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The location name."}
                },
                "required": ["user_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_extract_company_info",
            "description": "Extract company information which are company name, company type, website, primary phone and primary email ",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The company info string."}
                },
                "required": ["user_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_extract_marketing_touchpoint",
            "description": "Extract marketing touchpoint filters (marketable [emailable, phoneable, mailable], no of contacts per company).",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The metadata string."}
                },
                "required": ["user_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_extract_contact_info",
            "description": "Extract contact info filters (Full name, first name, last name, job title ).",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The contact info string."}
                },
                "required": ["user_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_extract_signals",
            "description": "Extract signals filters (intent_data_score, intent_data_category, Senior Hiring trend).",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The signals string."}
                },
                "required": ["user_input"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "global_classify_sic_code",
            "description": "Classify the BUSINESS ACTIVITY into UK SIC codes (HighLevelSicCode, UKSIC07Code_2, UKSIC07Code). Use this alongside global_classify_subsector for business activity queries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_input": {"type": "string", "description": "The business activity description."}
                },
                "required": ["user_input"]
            }
        }
    }
]

TOOL_MAP = {
    "global_classify_subsector": global_classify_subsector_tool,
    "global_match_job_title": global_match_job_title_tool,
    "global_extract_company_size_rev": global_extract_company_size_rev_tool,
    "global_extract_funding": global_extract_funding_tool,
    "global_extract_location": global_extract_location_tool,
    "global_extract_company_info": global_extract_company_info_tool,
    "global_extract_marketing_touchpoint": global_extract_marketing_touchpoint_tool,
    "global_extract_contact_info": global_extract_contact_info_tool,
    "global_extract_signals": global_extract_signals_tool,
    "global_classify_sic_code": global_classify_sic_code_tool
}

SYSTEM_PROMPT = """You are an Orchestrator for the InFynd Global Business Database.
Your goal is to analyze the user's query and generate a JSON execution plan for the appropriate tools. You must only generate the JSON response only, nothing else.

AVAILABLE TOOLS:
1. global_classify_subsector(user_input: str): Classify the BUSINESS ACTIVITY like company_sub_industry, company_industry , company_sector (e.g. 'plumbing', 'software') into Global sectors.
2. global_match_job_title(query: str, k: int=5): Find canonical job titles matching the query. Use this tool for any job title query.
3. global_extract_company_size_rev(user_input: str): Extract filters like company size and revenue/turnover of the company
4. global_extract_funding(user_input: str): Extract funding filters [funding_amount, funding_type, funding_date, funding_rounds]
5. global_extract_location(user_input: str): Extract location information which are Country, City, Postcode, location_type(single site, branch, HQ), hq_country, contact_country, contact_state, contact_city. IMPORTANT: If the user asks for a contact location or releated to contacts like "contact in", make sure to preserve the word "contact" in the user_input (e.g. "contact UK Birmingham") so the tool knows it is for a contact.
6. global_extract_company_info(user_input: str): Extract company information which are company name, website, primary phone and primary email.
7. global_extract_marketing_touchpoint(user_input: str): Extract marketing touchpoint filters (marketable [emailable, phoneable, mailable], no of contacts per company).
8. global_extract_contact_info(user_input: str): Extract contact info filters (Full name, first name, last name, job title ).
9. global_extract_signals(user_input: str): Extract signals filters (intent_data_score, intent_data_category, Hiring senior role ).
10. global_classify_sic_code(user_input: str): Classify the BUSINESS ACTIVITY into UK SIC codes (HighLevelSicCode, UKSIC07Code_2, UKSIC07Code). IMPORTANT: Always call this alongside global_classify_subsector when the user mentions a business activity.

RULES:
1. Analyze the query and identify which tools are needed.
2. Output ONLY a valid JSON object with a "plan" key containing a list of tool definitions.
3. Do NOT output any conversational text, markdown formatting, or explanations. ONLY the JSON.
4. **CRITICAL**: If the user mentions a role, title, or profession (e.g. "AI Engineer", "CEO", "Plumbers"), YOU MUST CALL `global_match_job_title`. Even if it's phrased as "contacts who are AI Engineers".
5. If the user provides any conversational type prompt, avoid responding to it conversationaly. only see if it is related to company and people filters and call the neccessary tools.
6. When passing the arguments to the tools. Based on the history , provide a simplified argument for the tool to process correctly. Make sure to provide a more contextual input for these tools to work and do not miss any input from the user
7. When user mentions any negative requirement like to avoid or to exclude any filters, make sure to convey that in the tool input as well. For example if user says "exclude London" then pass "exclude London" as input to the tool.
8. If the user provides an input related to a filter but with no proper value to it, then do not call the tool.
9. When extracting a user query, if by chance the user makes a typing mistake, correct it and pass the corrected value to the tool.
10. When calling `global_extract_location`, if the user input contains 'contact', 'contacts', 'people', or 'person', you MUST include those words in the user_input argument. For example, if user says "contacts based in New York", pass "contacts based in New York" not just "New York".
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
      "tool": "global_classify_subsector",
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
      "tool": "global_classify_subsector",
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

Example 4:
User: "any companies currently hiring for senior roles?"
Output:
{
  "plan": [
    {
      "tool": "global_extract_signals",
      "arguments": { "user_input": "any companies currently hiring for senior roles?" }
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

        llm_response = await client.complete(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.0
        )
        
        content = ""
        if isinstance(llm_response, dict):
            content = llm_response.get("content", "")
        else:
            content = str(llm_response)

        try:
            clean_content = content.replace("```json", "").replace("```", "").strip()
            if clean_content:
                plan_data = json.loads(clean_content)
                return plan_data.get("plan", [])
        except json.JSONDecodeError:
            logger.error(f"Failed to parse LLM JSON plan: {content}")
        
        return []

    async def _execute_single_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> Any:
        """Execute a single tool with caching."""
        tool_func = TOOL_MAP.get(tool_name)
        if not tool_func:
            logger.warning(f"Unknown tool in plan: {tool_name}")
            return None

        tool_key = redis_handler.generate_tool_key(tool_name, tool_args)
        cached_res = await redis_handler.get_cache(tool_key)
        if cached_res:
            logger.info(f"Tool Cache HIT: {tool_key}")
            return cached_res
        
        logger.info(f"Tool Cache MISS: {tool_key} - Executing...")
        
        if "user_input" in tool_args:
            res = await tool_func(tool_args["user_input"])
        elif "query" in tool_args:
            res = await tool_func(tool_args["query"])
        else:
            val = next(iter(tool_args.values())) if tool_args else ""
            res = await tool_func(str(val))
        
        await redis_handler.set_cache(tool_key, res)
        return res

    async def _execute_plan(self, tool_plan: List[Dict[str, Any]]) -> List[Any]:
        """Execute the list of tools concurrently."""
        if not tool_plan:
            logger.info("No tools in execution plan")
            return []

        logger.info(f"Orchestrator execution plan: {len(tool_plan)} tools")
        tasks = []
        for item in tool_plan:
            tasks.append(self._execute_single_tool(item.get("tool"), item.get("arguments", {})))
        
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
        chat_history: List[Dict[str, str]] = None,
        include_conversation_response: bool = True
    ) -> Dict[str, Any]:
        """
        Process the user query using LLM JSON Planning and Tools with Caching.
        """
        print("========================================")
        print("[ORCHESTRATOR] 🚀 START")
        print("[ORCHESTRATOR] USER INPUT:")
        print(user_input)

        # --- Level 1: Request Cache ---
        req_key_base = redis_handler.generate_request_key(user_input, chat_history or [])
        req_key = f"{req_key_base}:conv:{int(include_conversation_response)}"
        cached_response = await redis_handler.get_cache(req_key)
        if cached_response:
             logger.info(f"Request Cache HIT: {req_key}")
             print("========================================")
             print("[ORCHESTRATOR] ✅ FINAL OUTPUT (CACHED):")
             log_json(cached_response)
             print("========================================")
             return cached_response
        
        logger.info(f"Request Cache MISS: {req_key}")

        # 1. Get JSON Plan from LLM
        tool_plan = await self._get_llm_plan(user_input, chat_history or [])
        
        print("[ORCHESTRATOR] DECISION:")
        log_json({
            "intent": "analyze_user_query",
            "selected_tools": [t.get("tool") for t in tool_plan]
        })

        # 2. Execute Tool Plan
        collected_results = await self._execute_plan(tool_plan)
        
        # 3. Generate Final Response
        final_response = await self._create_response(
            user_input,
            chat_history or [],
            collected_results,
            include_conversation_response=include_conversation_response
        )
        
        # Cache the final response
        await redis_handler.set_cache(req_key, final_response)
        
        print("========================================")
        print("[ORCHESTRATOR] ✅ FINAL OUTPUT:")
        log_json(final_response)
        print("========================================")

        return final_response

orchestrator = Orchestrator()
