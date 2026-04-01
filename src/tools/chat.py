import logging
import json
import aiofiles
from typing import Any, Optional
from pathlib import Path
from src.utils.llm import LLMClient

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "src" / "prompts"

def _gcr_build_safe_template(template: str) -> str:
    # Basic safety replacement if needed, though Jinja handling in Python usually safer with proper env.
    # The original code did manual string replacements.
    # safe_tpl = template.replace("{", "{{").replace("}", "}}")...
    # For now, let's assume the template is standard Jinja or f-string compatible.
    # Original code replacement logic:
    safe_tpl = template.replace("{", "{{").replace("}", "}}")
    safe_tpl = (
        safe_tpl
        .replace("{{history}}", "{history}")
        .replace("{{current_input}}", "{current_input}")
        .replace("{{filter_results}}", "{filter_results}")
    )
    return safe_tpl

def _try_load_json(text: str) -> Optional[Any]:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None

def _extract_json_from_text(text: str) -> Optional[Any]:
    if not isinstance(text, str):
        return None

    cleaned = text.strip()
    if not cleaned:
        return None

    # 1) Direct parse
    parsed = _try_load_json(cleaned)
    if parsed is not None:
        return parsed

    # 2) Markdown code fence parse
    if "```json" in cleaned:
        fenced = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
        parsed = _try_load_json(fenced)
        if parsed is not None:
            return parsed
    elif "```" in cleaned:
        fenced = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
        parsed = _try_load_json(fenced)
        if parsed is not None:
            return parsed

    # 3) Raw JSON object/array scan
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch not in "[{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[idx:])
            return parsed
        except json.JSONDecodeError:
            continue

    return None

def log_json(data):
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))

async def generate_conversation_response(
    history: str,
    current_input: str,
    filter_results: Any,
    conversation_prompt_template: str = None
) -> Any:
    """Generate final conversation response."""
    print("----------------------------------------")
    print("[TOOL:generate_conversation_response] 🛠 INPUT:")
    log_json({
        "history": history,
        "current_input": current_input,
        "filter_results": filter_results
    })

    print("[TOOL:generate_conversation_response] PROCESS:")
    print("Executing business logic...")

    try:
        if not conversation_prompt_template:
            async with aiofiles.open(PROMPTS_DIR / "conversation.jinja2", "r", encoding="utf-8") as f:
                conversation_prompt_template = await f.read()

        # The original used client.chat.completions.create with "user/system" roles.
        # Our LLMClient.complete uses standard call.
        
        # We need to format the prompt.
        safe_tpl = _gcr_build_safe_template(conversation_prompt_template)
        
        prompt = safe_tpl.format(
            history=history,
            current_input=current_input,
            filter_results=json.dumps(filter_results, indent=2),
        )
        
        client = LLMClient(observation_name="conversation_response")
        # The prompt is essentially a system prompt instructing how to respond.
        
        response_text = await client.complete(
            prompt="Generate response based on the system instructions.",
            system_prompt=prompt,
            temperature=0.7
        )

        parsed = _extract_json_from_text(response_text)
        
        print("[TOOL:generate_conversation_response] OUTPUT:")
        log_json(parsed or response_text)
        
        if parsed is not None:
            return parsed

        # Fallback when response is not valid JSON
        fallback = [{
            "followUpQuestion": "Is there anything else?", 
            "content1": str(response_text)
        }]
        return fallback
             
    except Exception as e:
        print("========================================")
        print("[ERROR] ❌ FAILURE")
        print(str(e))
        logger.error(f"Conversation response generation failed: {e}")
        return [{
            "followUpQuestion": "Error generating response", 
            "content1": "I encountered an error."
        }]
