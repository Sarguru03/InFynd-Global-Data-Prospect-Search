import json
import logging
import os
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv
from langfuse.openai import AsyncOpenAI

logger = logging.getLogger(__name__)


def _first_non_empty(*values: Optional[str]) -> Optional[str]:
    for value in values:
        if value and str(value).strip():
            return str(value).strip()
    return None


def log_json(data: Any) -> None:
    """Pretty-print JSON for console logging."""
    print(json.dumps(data, indent=2))


class LLMClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        observation_name: Optional[str] = None
    ):
        load_dotenv()
        
        # Map the environment variables to the standard Langfuse ones
        lf_pub = _first_non_empty(os.getenv("LANGFUSEPUBLICKEY"))
        lf_sec = _first_non_empty(os.getenv("LANGFUSESECRETKEY"))
        lf_host = _first_non_empty(os.getenv("LANGFUSEBASEURL"), "https://cloud.langfuse.com")
        
        if lf_pub:
            os.environ["LANGFUSE_PUBLIC_KEY"] = lf_pub
        if lf_sec:
            os.environ["LANGFUSE_SECRET_KEY"] = lf_sec
        if lf_host:
            os.environ["LANGFUSE_BASE_URL"] = lf_host

        raw_api_url = base_url or os.getenv("LLMAPIURL")
        self.model = model or os.getenv("LLMMODEL", "gpt-4.1-mini")
        self.timeout = 180
        self.observation_name = observation_name or "llm-completion"
        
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

        # mTLS Configuration
        self.cert_path = os.path.join(os.getcwd(), "mtls", "llm")
        self.ca_cert = os.path.join(self.cert_path, "ca.crt")
        self.client_cert = os.path.join(self.cert_path, "client.crt")
        self.client_key = os.path.join(self.cert_path, "client.key")
        
        self.use_mtls = (
            os.path.exists(self.ca_cert) and 
            os.path.exists(self.client_cert) and 
            os.path.exists(self.client_key)
        )
        
        if self.use_mtls:
            logger.info(f"mTLS enabled. Using certificates from {self.cert_path}")
            http_client = httpx.AsyncClient(
                verify=False,
                cert=(self.client_cert, self.client_key),
                timeout=self.timeout
            )
        else:
            logger.info("mTLS disabled. Certificates not found.")
            http_client = httpx.AsyncClient(timeout=self.timeout)

        if lf_pub and lf_sec:
            logger.info("Langfuse tracking enabled for AsyncOpenAI")
        else:
            logger.warning("Langfuse keys not configured. Tracing might not work.")

        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            http_client=http_client
        )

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
                "url": str(self.client.base_url),
                "model": usage_model,
                "payload": kwargs
            })

            logger.info(f"Sending request via AsyncOpenAI to {self.client.base_url}")
            response = await self.client.chat.completions.create(**kwargs)
            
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
            
            print("----------------------------------------")
            print("[LLM] RESPONSE:")
            print(msg.content or "<Tool Call>")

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
                    "content": msg.content or "",
                    "tool_calls": formatted_tools
                }
            
            # Return content directly
            return msg.content or ""
            
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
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
            return json.loads(response_text)
        except json.JSONDecodeError:
            logger.error(f"Failed to parse JSON response: {response_text}")
            raise
