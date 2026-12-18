import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

PROJECT_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=PROJECT_ENV_PATH, override=False)

from langfuse.openai import AsyncOpenAI

logger = logging.getLogger(__name__)


def _first_non_empty(*values: Optional[str]) -> Optional[str]:
    for value in values:
        if value and str(value).strip():
            return str(value).strip()
    return None


_REASONING_RE = re.compile(r"<reasoning>.*?</reasoning>", re.DOTALL)


def _strip_reasoning(text: Optional[str]) -> str:
    """gpt-oss models on Bedrock may prepend <reasoning>...</reasoning> to the content."""
    if not text:
        return ""
    return _REASONING_RE.sub("", text).strip()


def log_json(data: Any) -> None:
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))



def _parse_json_lenient(text: str) -> Any:
    """Parse model output as JSON, tolerating wrappers and trailing junk.

    Models occasionally return a valid JSON value followed by stray characters
    (for example an extra ``]``) or preceded by a ``<reasoning>`` block. Try a strict
    parse first, then fall back to decoding the first complete JSON value.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError as first_error:
        candidate = text.rsplit("</reasoning>", 1)[1] if "</reasoning>" in text else text
        decoder = json.JSONDecoder()
        for index, char in enumerate(candidate):
            if char not in "[{":
                continue
            try:
                value, _end = decoder.raw_decode(candidate[index:])
            except json.JSONDecodeError:
                continue
            logger.warning("Recovered JSON from a model response with extra surrounding text.")
            return value
        raise first_error


class LLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        observation_name: Optional[str] = None
    ):
        load_dotenv()
        
        # Accept standard Langfuse variable names and the legacy compact names
        # used by this project's existing .env file.
        lf_pub = _first_non_empty(os.getenv("LANGFUSE_PUBLIC_KEY"), os.getenv("LANGFUSEPUBLICKEY"))
        lf_sec = _first_non_empty(os.getenv("LANGFUSE_SECRET_KEY"), os.getenv("LANGFUSESECRETKEY"))
        lf_host = _first_non_empty(
            os.getenv("LANGFUSE_BASE_URL"),
            os.getenv("LANGFUSE_HOST"),
            os.getenv("LANGFUSEBASEURL"),
        )
        
        if lf_pub:
            os.environ["LANGFUSE_PUBLIC_KEY"] = lf_pub
        if lf_sec:
            os.environ["LANGFUSE_SECRET_KEY"] = lf_sec
        if lf_host:
            os.environ["LANGFUSE_BASE_URL"] = lf_host

        raw_api_url = base_url or os.getenv("OPENAI_LLM_URL")
        self.model = model or os.getenv("OPENAI_LLM_MODEL", "gpt-4.1-mini")
        self.fallback_model = os.getenv("FALLBACK_OPENAI_LLM_MODEL", self.model)
        self.timeout = 180
        self.observation_name = observation_name or "llm-completion"
        fallback_setting = _first_non_empty(
            os.getenv("LLM_fallback"),
            os.getenv("LLM_FALLBACK"),
            "false",
        )
        self.llm_fallback_enabled = fallback_setting.casefold() in {"1", "true", "yes", "on"}
        
        # Determine base path from the api url
        self.base_url = None
        if raw_api_url:
            if raw_api_url.endswith("/chat/completions"):
                self.base_url = raw_api_url.replace("/chat/completions", "/")
            elif raw_api_url.endswith("/responses"):
                self.base_url = raw_api_url.replace("/responses", "/")
            else:
                self.base_url = raw_api_url

        self.api_key = api_key or _first_non_empty(os.getenv("OPENAIAPIKEY"), os.getenv("OPENAI_API_KEY"), "dummy-key")

        http_client = httpx.AsyncClient(timeout=self.timeout)

        if lf_pub and lf_sec:
            logger.info("Langfuse tracking enabled for AsyncOpenAI")
        else:
            logger.warning("Langfuse keys not configured. Tracing might not work.")

        # Fallback: OpenAI
        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            http_client=http_client
        )

        # Primary: AWS Bedrock (OpenAI-compatible endpoint)
        self.bedrock_model = _first_non_empty(os.getenv("BEDROCKMODEL"), "openai.gpt-oss-20b-1:0")
        self.bedrock_url = _first_non_empty(os.getenv("BEDROCKURL"))
        bedrock_api_key = _first_non_empty(os.getenv("BEDROCKAPIKEY"))

        self.bedrock_client: Optional[AsyncOpenAI] = None
        if bedrock_api_key:
            self.bedrock_client = AsyncOpenAI(
                api_key=bedrock_api_key,
                base_url=self.bedrock_url,
                http_client=httpx.AsyncClient(timeout=self.timeout)
            )
            logger.info(f"Bedrock primary LLM enabled: {self.bedrock_model} @ {self.bedrock_url}")
        else:
            logger.warning("BEDROCKAPIKEY not configured. Using OpenAI only.")

    def _prepare_messages(
        self,
        prompt: Optional[str],
        system_prompt: Optional[str],
        messages: Optional[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        if messages is None:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            if prompt:
                messages.append({"role": "user", "content": prompt})
        return messages

    async def complete(
        self, 
        prompt: Optional[str] = None, 
        system_prompt: Optional[str] = None, 
        messages: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        model: Optional[str] = None,
        observation_name: Optional[str] = None
    ) -> Any:
        
        # Create a clean message list to avoid modifying the original list
        messages = self._prepare_messages(prompt, system_prompt, messages)
        usage_model = model or self.model
        obs_name = observation_name or self.observation_name
        
        if self.bedrock_client is not None:
            try:
                return await self._request(
                    self.bedrock_client, self.bedrock_model, messages, tools, temperature, obs_name
                )
            except Exception as e:
                if not self.llm_fallback_enabled:
                    logger.error("Bedrock request failed and LLM fallback is disabled: %s", e)
                    raise
                usage_model = model or self.fallback_model
                logger.warning(f"Bedrock request failed, falling back to OpenAI ({usage_model}): {e}")

        return await self._request(self.client, usage_model, messages, tools, temperature, obs_name)

    async def _request(
        self,
        client: AsyncOpenAI,
        usage_model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        obs_name: str
    ) -> Any:
        kwargs: Dict[str, Any] = {
            "model": usage_model,
            "messages": messages,
            "temperature": temperature,
            "name": obs_name,
        }

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            print("----------------------------------------")
            print("[LLM] PROMPT:")
            log_json(messages)

            print("----------------------------------------")
            print("[API] REQUEST:")
            log_json({
                "url": str(client.base_url),
                "model": usage_model,
                "payload": kwargs
            })

            logger.info(f"Sending request via AsyncOpenAI to {client.base_url}")
            response = await client.chat.completions.create(**kwargs)

            print("----------------------------------------")
            print("[API] RESPONSE:")
            # Convert response to dict for logging if possible, otherwise use str
            try:
                log_json(response.model_dump())
            except Exception:
                print(str(response))

            if not response.choices:
                logger.error("Empty choices in response")
                raise ValueError("Unexpected empty response from LLM")

            choice = response.choices[0]
            msg = choice.message
            content = _strip_reasoning(msg.content)

            print("----------------------------------------")
            print("[LLM] RESPONSE:")
            print(content or "<Tool Call>")

            # Check for tool calls
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                formatted_tools = []
                for t in msg.tool_calls:
                    if t.type == "function":
                        formatted_tools.append({
                            "type": "function",
                            "function": {
                                "name": t.function.name,
                                "arguments": t.function.arguments
                            }
                        })

                return {
                    "content": content,
                    "tool_calls": formatted_tools
                }

            if not content and client is self.bedrock_client:
                # Empty Bedrock output -> trigger OpenAI fallback
                raise ValueError(f"Empty content in LLM response from {usage_model}")

            # Return content directly
            return content

        except Exception as e:
            logger.error(f"LLM request failed ({usage_model}): {e}")
            raise

    async def complete_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        observation_name: Optional[str] = None
    ) -> Any:
        """Helper to get JSON response from LLM."""
        response_text = await self.complete(
            prompt,
            system_prompt,
            temperature=0.1,
            observation_name=observation_name
        )
        
        # Clean markdown
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        try:
            return _parse_json_lenient(response_text)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse JSON response: {response_text}")
            raise
