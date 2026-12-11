import hashlib
import json
import logging
import os
from typing import Any, Dict, List, Optional

import redis.asyncio as redis
from nltk.stem import PorterStemmer

logger = logging.getLogger("RedisHandler")

_CACHE_INPUT_WORDS = {
    "global_classify_industry": {
        "find", "search", "show", "company", "compani", "business", "businesses",
        "in", "the", "for", "me", "that", "which",
    },
    "global_extract_location": {
        "find", "search", "show", "company", "compani", "business", "businesses",
        "from", "the", "in", "at", "near", "located", "locat", "based", "base",
        "headquartered", "headquart", "for", "me",
    },
    "global_match_job_title": {
        "find", "search", "show", "company", "compani", "business", "businesses",
        "the", "for", "me", "who", "that", "have", "with", "a", "an",
        "are", "is", "in",
    },
    "global_extract_signals": {
        "find", "search", "show", "company", "compani", "business", "businesses",
        "the", "for", "me", "in", "about",
    },
}


class RedisHandler:
    def __init__(self, host: Optional[str] = None, port: Optional[int] = None, db: Optional[int] = None):
        self._url = (os.getenv("REDIS_URL") or "").strip() or None
        self._username = (os.getenv("REDIS_USERNAME") or "").strip() or None
        self._password = (os.getenv("REDIS_PASSWORD") or "").strip() or None

        # REDIS_URL can provide just the endpoint while DB and ACL credentials
        # remain independently configurable through their dedicated variables.
        if self._url:
            self._host = host or "localhost"
            self._port = port or 6379
            db_value = db if db is not None else (os.getenv("REDIS_DB") or "").strip()
            if db_value is not None and str(db_value).strip():
                try:
                    self._db = int(db_value)
                except (TypeError, ValueError) as exc:
                    raise ValueError("REDIS_DB must be an integer index") from exc
            else:
                self._db = None
        else:
            self._host = (host or os.getenv("REDIS_HOST") or "localhost").strip()
            port_value = port if port is not None else (os.getenv("REDIS_PORT") or "6379").strip()
            db_value = db if db is not None else (os.getenv("REDIS_DB") or "1").strip()
            try:
                self._port = int(port_value)
            except (TypeError, ValueError) as exc:
                raise ValueError("REDIS_PORT must be an integer when REDIS_URL is not set") from exc
            try:
                self._db = int(db_value)
            except (TypeError, ValueError) as exc:
                raise ValueError("REDIS_DB must be an integer index when REDIS_URL is not set") from exc
        self._redis: Optional[redis.Redis] = None
        self.stemmer = PorterStemmer()
        logger.info(
            "Initialized Redis Handler using URL with separate DB/auth settings"
            if self._url
            else f"Initialized Redis Handler config at {self._host}:{self._port}/{self._db}"
        )

    def _get_redis(self) -> redis.Redis:
        """Lazily create Redis connection in the current event loop."""
        if self._redis is None:
            if self._url:
                options: Dict[str, Any] = {"decode_responses": True}
                if self._db is not None:
                    options["db"] = self._db
                if self._username is not None:
                    options["username"] = self._username
                if self._password is not None:
                    options["password"] = self._password
                self._redis = redis.from_url(self._url, **options)
            else:
                self._redis = redis.Redis(
                    host=self._host,
                    port=self._port,
                    db=self._db,
                    username=self._username,
                    password=self._password,
                    decode_responses=True,
                )
        return self._redis

    async def get_cache(self, key: str) -> Optional[Any]:
        """Retrieve value from cache."""
        try:
            val = await self._get_redis().get(key)
            if val:
                return json.loads(val)
            return None
        except Exception as e:
            logger.error(f"Redis Get Error: {e}")
            return None

    async def set_cache(self, key: str, value: Any, ttl: int = 3600) -> bool:
        """Set value in cache with TTL."""
        try:
            val_str = json.dumps(value)
            await self._get_redis().set(key, val_str, ex=ttl)
            return True
        except Exception as e:
            logger.error(f"Redis Set Error: {e}")
            return False

    def normalize_input(self, text: str) -> str:
        """
        Normalize input string by stemming words.
        Example: "plumbing companies" -> "plumb compani"
        """
        if not text:
            return ""
        return " ".join(self.stemmer.stem(word) for word in text.lower().split())

    def generate_tool_key(self, tool_name: str, args: Dict[str, Any]) -> str:
        """
        Generate a deterministic cache key for a tool call.
        Normalizes tool inputs using stemming and removes generic request wording
        for filter tools so chat and dedicated endpoints can share results.
        """
        norm_args = {
            key: self._normalize_tool_cache_input(tool_name, key, value)
            if isinstance(value, str)
            else value
            for key, value in args.items()
        }
        
        # Sort keys for determinism
        args_str = json.dumps(norm_args, sort_keys=True)
        args_hash = hashlib.md5(args_str.encode()).hexdigest()
        return f"tool:{tool_name}:{args_hash}"

    def _normalize_tool_cache_input(self, tool_name: str, arg_name: str, value: str) -> str:
        normalized = self.normalize_input(value)
        if arg_name in {"user_input", "query"}:
            ignored_words = _CACHE_INPUT_WORDS.get(tool_name, set())
            normalized = " ".join(
                word for word in normalized.split() if word not in ignored_words
            )
        return normalized

    def generate_request_key(self, user_input: str, history: List[Dict[str, Any]]) -> str:
        """
        Generate key for full request caching (Level 1).
        """
        # Normalize current input
        norm_input = self.normalize_input(user_input)
        
        # Hash history content (to ensure context is same)
        # We only care about content, not timestamps etc relevant to logic
        history_str = json.dumps(history, sort_keys=True)
        hist_hash = hashlib.md5(history_str.encode()).hexdigest()
        
        return f"req:{hashlib.md5(norm_input.encode()).hexdigest()}:{hist_hash}"
