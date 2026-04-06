
import os
import json
import hashlib
import logging
from typing import Optional, Any
import redis.asyncio as redis
from nltk.stem import PorterStemmer

logger = logging.getLogger("RedisHandler")

class RedisHandler:
    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        self._host = host
        self._port = port
        self._db = db
        self._redis: Optional[redis.Redis] = None
        self.stemmer = PorterStemmer()
        logger.info(f"Initialized Redis Handler config at {host}:{port}/{db}")

    def _get_redis(self) -> redis.Redis:
        """Lazily create Redis connection in the current event loop."""
        if self._redis is None:
            self._redis = redis.Redis(
                host=self._host, port=self._port, db=self._db,
                decode_responses=True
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
        words = text.lower().split()
        stemmed = [self.stemmer.stem(w) for w in words]
        return " ".join(stemmed)

    def generate_tool_key(self, tool_name: str, args: dict) -> str:
        """
        Generate a deterministic cache key for a tool call.
        Normalizes string arguments using stemming.
        """
        # Create a normalized copy of args
        norm_args = {}
        for k, v in args.items():
            if isinstance(v, str):
                norm_args[k] = self.normalize_input(v)
            else:
                norm_args[k] = v
        
        # Sort keys for determinism
        args_str = json.dumps(norm_args, sort_keys=True)
        args_hash = hashlib.md5(args_str.encode()).hexdigest()
        return f"tool:{tool_name}:{args_hash}"

    def generate_request_key(self, user_input: str, history: list) -> str:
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
