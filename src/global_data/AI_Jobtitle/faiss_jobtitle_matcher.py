import os
import json
import logging
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import difflib
import aiofiles
from pydantic import BaseModel, Field
from fuzzywuzzy import fuzz
from dotenv import load_dotenv
from gensim.models import KeyedVectors
from nltk.stem import PorterStemmer
from src.utils.llm import LLMClient

# Attempt to import redis_client
try:
    from redis_client import get_cache, set_cache
except ImportError:
    import sys
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    try:
        from redis_client import get_cache, set_cache
    except ImportError:
        # Fallback if redis_client is still not found
        async def get_cache(key): return None
        async def set_cache(key, val, ttl=None): pass

# Initialize stemmer
stemmer = PorterStemmer()
CURRENT_FILE_PATH = Path(__file__).resolve()
MODULE_DIR = CURRENT_FILE_PATH.parent
SRC_ROOT = CURRENT_FILE_PATH.parents[2]
CONFIG_DIR = MODULE_DIR / "config"
PROMPTS_DIR = MODULE_DIR / "prompts"
CACHE_TTL_SECONDS = 1209600
JOB_RESPONSE_COLUMNS = ("contact_job_title", "contact_job_function", "contact_job_level")
VALID_INTENT_TYPES = {"job_function", "job_level", "job_title"}
VALID_FORMATS = {"include", "exclude"}
SPLIT_ALIAS_PREFIX = "job_title_alias_map_part_"
SPLIT_ALIAS_SUFFIX = ".json"

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False

if logger.hasHandlers():
    logger.handlers.clear()

try:
    log_dir = SRC_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    file_handler = logging.FileHandler(log_dir / "job_title.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    
except Exception as e:
    print(f"Failed to configure file logging: {e}")
    logging.basicConfig(level=logging.INFO)

class LLMConfig:
    """Configuration for LLM API access."""
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        fallback_model: Optional[str] = None,
        max_tokens: int = 100,
        timeout: int = 60
    ):
        if api_key is None:
            api_key = os.getenv("OPENAIAPIKEY", "")
        self.API_KEY = api_key or ""
        self.API_BASE_URL = api_base_url or os.getenv("LLMAPIURL")
        self.MODEL_NAME = model_name or os.getenv("LLMMODEL", "gpt-4.1-mini")
        self.FALLBACK_MODEL = fallback_model or os.getenv("FALLBACKLLMMODEL", "gpt-4.1")
        self.MAX_TOKENS = int(os.getenv("MAXTOKENS", str(max_tokens)))
        self.TIMEOUT = int(os.getenv("REQUESTTIMEOUT", str(timeout)))

class JobTitleMatch(BaseModel):
    """Model for validated job title matches."""
    title: str
    score: float
    is_valid: bool = True
    confidence: Optional[float] = None
    aliases: List[str] = Field(default_factory=list)

class FAISSJobTitleMatcher:
    """Handles embedding-based semantic matching for job titles using precomputed KeyedVectors with optional LLM validation."""
    
    def __init__(
        self,
        alias_map_path: Optional[str],
        model_name: Optional[str] = None,
        llm_config: Optional[LLMConfig] = None,
        enable_llm_validation: bool = False,
        embedding_bin_path: Optional[str] = None,
    ):
        self.alias_map_path = alias_map_path
        self.embedding_bin_path = embedding_bin_path or self._infer_default_embedding_path(alias_map_path)
        self.model_name = model_name
        self.llm_config = llm_config
        self.enable_llm_validation = enable_llm_validation and (llm_config is not None)

        self.alias_map: Dict[str, List[str]] = {}
        self.key_list: List[str] = []
        self.embedding_metadata: Dict[str, Any] = {}
        self.vector_store: Optional[KeyedVectors] = None
        self._vocab_tokens_cache: Optional[List[str]] = None
        self._vocab_simple_cache: Optional[List[Tuple[str, str]]] = None
        self._normalized_token_lookup: Dict[str, str] = {}

        # Load job_function and job_level lookups
        self.job_functions: Dict[str, str] = {}  # lowercase -> original case
        self.job_levels: Dict[str, str] = {}     # lowercase -> original case
        self._load_job_function_and_level()

        if self.alias_map_path:
            self._load_alias_map()

        self.embedding_metadata = self._load_embedding_metadata()
        if not self.model_name:
            self.model_name = self.embedding_metadata.get("model_name")
        elif (
            self.embedding_metadata.get("model_name")
            and self.embedding_metadata["model_name"] != self.model_name
        ):
            logger.warning(
                "Embedding metadata indicates model '%s' but '%s' was requested.",
                self.embedding_metadata["model_name"],
                self.model_name,
            )

        self.vector_store = self._load_vector_store()
        self.vector_tokens = list(self.vector_store.key_to_index.keys()) if self.vector_store else []
        self._reset_vocab_cache()
        self._build_normalized_lookup()

        if not self.key_list:
            self.key_list = self.vector_tokens

    def _load_job_function_and_level(self) -> None:
        """Load job_function.json and job_title_level.json for deterministic matching."""
        self._load_lookup_file(CONFIG_DIR / "job_function.json", "job_function", self.job_functions)
        self._load_lookup_file(CONFIG_DIR / "job_title_level.json", "job_title_level", self.job_levels)

    def _load_lookup_file(self, path: Path, field_name: str, target: Dict[str, str]) -> None:
        try:
            if not path.exists():
                return

            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for item in data:
                val = item.get(field_name, "")
                if val:
                    normalized = val.strip()
                    target[normalized.lower()] = normalized

            logger.info("Loaded %d %s values from %s", len(target), field_name, path)
        except Exception as e:
            logger.error("Failed to load %s: %s", path.name, e)

    def classify_term(self, term: str) -> Tuple[str, Optional[str]]:
        """Classify a term as job_function, job_level, or job_title.
        
        Returns: (column_name, matched_value) where matched_value is the
        original-case value from the JSON config, or None if it falls through
        to FAISS embedding search.
        
        Priority: job_function -> job_level -> job_title (embedding fallback)
        """
        normalized = term.strip().lower()
        
        # 1. Check job_function first
        if normalized in self.job_functions:
            return "contact_job_function", self.job_functions[normalized]
        
        # 2. Check job_level
        if normalized in self.job_levels:
            return "contact_job_level", self.job_levels[normalized]
        
        # 3. Falls through to FAISS embedding search
        return "contact_job_title", None
        
    def _infer_default_embedding_path(self, alias_map_path: Optional[str]) -> Optional[str]:
        if not alias_map_path:
            return None
        base_dir = os.path.dirname(alias_map_path)
        return os.path.join(base_dir, "job_title_embeddings.bin")

    def _load_embedding_metadata(self) -> Dict[str, Any]:
        if not self.embedding_bin_path:
            return {}
        meta_path = f"{self.embedding_bin_path}.meta.json"
        if not os.path.exists(meta_path):
            return {}
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                metadata = json.load(fh)
                logger.info("Loaded embedding metadata from %s", meta_path)
                return metadata
        except Exception as exc:
            logger.warning("Failed to read embedding metadata: %s", exc)
            return {}

    def _load_vector_store(self) -> KeyedVectors:
        if not self.embedding_bin_path:
            raise ValueError("embedding_bin_path must be provided to load job title embeddings.")
        if not os.path.exists(self.embedding_bin_path):
            raise FileNotFoundError(f"Embedding file not found: {self.embedding_bin_path}")

        logger.info("Loading job title embeddings from %s", self.embedding_bin_path)
        kv = KeyedVectors.load(self.embedding_bin_path, mmap='r')
        try:
            kv.fill_norms()
        except (AttributeError, ValueError):
            pass
        logger.info("Loaded %d embedding vectors (dim=%d)", len(kv.key_to_index), kv.vector_size)
        return kv

    def _load_alias_map(self) -> None:
        try:
            split_dir = os.path.join(self.alias_map_path, "split_job_titles")
            logger.info("Loading alias map from split files in: %s", split_dir)
            
            if not os.path.exists(split_dir):
                raise FileNotFoundError(f"Split job titles directory not found: {split_dir}")
            
            self.alias_map = {}
            split_files = self._get_split_alias_files(split_dir)
            
            if not split_files:
                raise FileNotFoundError(f"No split JSON files found in {split_dir}")
                
            for filename in split_files:
                file_path = os.path.join(split_dir, filename)
                try:
                    with open(file_path, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                        for key, value in data.items():
                            if key in self.alias_map:
                                self.alias_map[key].extend(alias for alias in value 
                                                         if alias not in self.alias_map[key])
                            else:
                                self.alias_map[key] = value
                except Exception as e:
                    logger.warning("Failed to load %s: %s", file_path, str(e))
                    continue
            
            self.key_list = list(self.alias_map.keys())
            logger.info("Loaded %d canonical job titles from %d split files", 
                       len(self.key_list), len(split_files))
        except Exception as exc:
            error_msg = f"Failed to load alias map from split files: {exc}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from exc

    def _get_split_alias_files(self, split_dir: str) -> List[str]:
        return sorted(
            filename for filename in os.listdir(split_dir)
            if filename.startswith(SPLIT_ALIAS_PREFIX) and filename.endswith(SPLIT_ALIAS_SUFFIX)
        )

    def _save_alias_map(self, canonical_title: str) -> None:
        """Write the updated alias map back to the last split file."""
        if not self.alias_map_path:
            return
        try:
            split_dir = os.path.join(self.alias_map_path, "split_job_titles")
            if not os.path.exists(split_dir):
                return
            split_files = self._get_split_alias_files(split_dir)
            if not split_files:
                return
            last_file = os.path.join(split_dir, split_files[-1])
            with open(last_file, "r", encoding="utf-8") as fh:
                last_file_data = json.load(fh)
            
            if canonical_title in self.alias_map:
                existing_aliases = set(last_file_data.get(canonical_title, []))
                new_aliases = [a for a in self.alias_map[canonical_title] 
                             if a != canonical_title and a not in existing_aliases]
                if new_aliases:
                    if canonical_title in last_file_data:
                        last_file_data[canonical_title].extend(new_aliases)
                    else:
                        last_file_data[canonical_title] = [canonical_title] + new_aliases
                    with open(last_file, "w", encoding="utf-8") as fh:
                        json.dump(last_file_data, fh, ensure_ascii=False, indent=2)
                    logger.info("Added %d new alias(es) for '%s' to %s", len(new_aliases), canonical_title, last_file)
        except Exception as exc:
            logger.error("Failed to persist alias map update for '%s': %s", canonical_title, exc)

    def _reset_vocab_cache(self) -> None:
        self._vocab_tokens_cache = None
        self._vocab_simple_cache = None

    def _build_normalized_lookup(self) -> None:
        self._normalized_token_lookup = {}
        for token in self.vector_tokens:
            normalized = self._normalize_token(token)
            if normalized:
                self._normalized_token_lookup.setdefault(normalized, token)

    @staticmethod
    def _normalize_token(text: str) -> str:
        return " ".join(str(text).strip().lower().split())

    def _simple_form(self, token: str) -> str:
        return self._normalize_token(token)

    @staticmethod
    def _variants(word: str) -> List[str]:
        w = word.lower().strip()
        if not w:
            return []

        base = w.rstrip("s")
        variants = {w, base}
        if w.endswith("er"):
            variants.add(w + "s")
            variants.add(w[:-2] + "ing")
        elif w.endswith("ing"):
            variants.add(w[:-3] + "er")
        else:
            variants.add(w + "s")
            variants.add(w + "ing")
        return list(variants)

    def _get_vocab_views(self) -> Tuple[List[str], List[Tuple[str, str]]]:
        if self._vocab_tokens_cache is not None and self._vocab_simple_cache is not None:
            return self._vocab_tokens_cache, self._vocab_simple_cache
        tokens = self.vector_tokens or []
        pairs = [(token, self._simple_form(token)) for token in tokens]
        self._vocab_tokens_cache = tokens
        self._vocab_simple_cache = pairs
        return tokens, pairs

    def _embedding_token_fallback(self, original_query: str, topn: int) -> List[Tuple[str, float]]:
        if not self.vector_store:
            return []
        tokens, pairs = self._get_vocab_views()
        if not tokens:
            return []
        normalized_query = self._normalize_token(original_query)
        simple_query = self._simple_form(original_query)
        kv = self.vector_store
        direct_token = self._normalized_token_lookup.get(normalized_query)

        # 1) Direct token search
        if direct_token and direct_token in kv.key_to_index:
            try:
                return [(t, float(s)) for t, s in kv.most_similar(direct_token, topn=topn)]
            except (KeyError, Exception):
                pass

        # 2) Vector search
        try:
            vec = kv.get_vector(direct_token or normalized_query)
            return [(t, float(s)) for t, s in kv.similar_by_vector(vec, topn=topn)]
        except (KeyError, Exception):
            pass

        # 3) Seed tokens expansion
        query_variants = self._variants(simple_query)
        seed_tokens = {raw for raw, simp in pairs if any(v and v in simp for v in query_variants)}
        if len(seed_tokens) < topn:
            simples = [simp for _, simp in pairs]
            close = difflib.get_close_matches(simple_query, simples, n=topn*2, cutoff=0.72)
            lookup = {simp: raw for raw, simp in pairs}
            for candidate in close:
                token = lookup.get(candidate)
                if token:
                    seed_tokens.add(token)

        if not seed_tokens:
            return []
        
        # Centroid logic
        vecs = []
        for token in seed_tokens:
            try:
                vecs.append(kv.get_vector(token))
            except KeyError:
                continue
        
        if not vecs:
            return [(t, 0.75) for t in list(seed_tokens)[:topn]]
        
        centroid = np.mean(np.vstack(vecs), axis=0)
        try:
            expanded = [(t, float(s)) for t, s in kv.similar_by_vector(centroid, topn=topn*2)]
        except Exception:
            expanded = []
            
        # Merge
        results = []
        seen = set()
        for token in list(seed_tokens)[:topn]:
            if token.lower() not in seen:
                seen.add(token.lower())
                results.append((token, 0.75))
        for token, score in expanded:
            if token.lower() not in seen:
                seen.add(token.lower())
                results.append((token, float(score)))
                if len(results) >= topn:
                    break
        return results

    async def _make_llm_request(self, system_prompt: str, user_prompt: str, model_name: Optional[str] = None) -> dict:
        if not self.llm_config:
            raise ValueError("LLM configuration missing")
        
        model = model_name or self.llm_config.MODEL_NAME
        client = LLMClient(
            base_url=self.llm_config.API_BASE_URL,
            model=model,
            observation_name="job_title_matcher"
        )
        try:
            content = await client.complete(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.0
            )
            # Normalize response to match existing expectations
            if isinstance(content, dict) and "content" in content:
                content = content["content"]
            return {"choices": [{"message": {"content": str(content)}}]}
        except Exception as e:
            fallback = self.llm_config.FALLBACK_MODEL
            if model != fallback and fallback:
                return await self._make_llm_request(system_prompt, user_prompt, fallback)
            raise RuntimeError(f"LLM request failed: {e}")

    async def parse_query_intent(self, user_input: str) -> List[Dict[str, str]]:
        cleaned = (user_input or "").strip()
        default_intent = {"contact_job_title": cleaned, "format": "include", "type": "job_title"}
        if not cleaned:
            return []
        if not self.llm_config:
            return [default_intent]
        
        try:
            async with aiofiles.open(PROMPTS_DIR / "job_title_identifier.jinja2", "r", encoding="utf-8") as f:
                identifier_prompt = await f.read()
            
            response = await self._make_llm_request(identifier_prompt, f"User query:\n{cleaned}\n\n")
            content = response["choices"][0]["message"]["content"]
            parsed = json.loads(content.strip())
            
            results = []
            for item in (parsed if isinstance(parsed, list) else [parsed]):
                if not isinstance(item, dict):
                    continue
                title = str(item.get("contact_job_title", cleaned)).strip()
                fmt = str(item.get("format", "include")).strip().lower()
                term_type = str(item.get("type", "job_title")).strip().lower()
                if term_type not in VALID_INTENT_TYPES:
                    term_type = "job_title"
                results.append({
                    "contact_job_title": title,
                    "format": fmt if fmt in VALID_FORMATS else "include",
                    "type": term_type
                })
            return results or [default_intent]
        except Exception as e:
            logger.warning("Intent parsing failed: %s", e)
            return [default_intent]

    async def _validate_matches_with_llm(self, query: str, matches: List[Tuple[str, float]]) -> Tuple[Optional[str], float]:
        if not matches:
            return None, 0.0
        if not self.llm_config:
            return matches[0][0], matches[0][1]
        
        q_norm = self._normalize_token(query)
        for match, score in matches:
            if q_norm == self._normalize_token(match):
                return match, max(score, 0.9)
            
        info = [f"{i+1}. {m} (score: {s:.1%})" for i, (m, s) in enumerate(matches[:5])]
        user_p = f"Query: \"{query}\"\nOptions:\n" + "\n".join(info) + "\nChoose the best match or 'NO_MATCH'."
        sys_p = "You are a job title expert. Respond ONLY with the title or 'NO_MATCH'."
        
        try:
            resp = await self._make_llm_request(sys_p, user_p)
            selected = resp["choices"][0]["message"]["content"].strip()
            if selected.upper() == "NO_MATCH":
                return matches[0][0], matches[0][1] * 0.9
            
            for match, score in matches:
                if selected.lower().replace(" ", "") == match.lower().replace(" ", ""):
                    return match, max(score, 0.9)
            return matches[0][0], matches[0][1] * 0.9
        except Exception:
            return matches[0][0], matches[0][1]

    async def _get_llm_fallback_match(self, query: str) -> Optional[Tuple[str, float, List[str]]]:
        if not self.llm_config:
            return None
        try:
            async with aiofiles.open(PROMPTS_DIR / "fallback_mapping_prompt.jinja2", "r", encoding="utf-8") as f:
                prompt = await f.read()
            resp = await self._make_llm_request(prompt, query, self.llm_config.FALLBACK_MODEL)
            titles = json.loads(resp["choices"][0]["message"]["content"].strip())
            if not titles or not isinstance(titles, list):
                return None
            
            best = titles[0]
            aliases = [a for a in titles[1:] if isinstance(a, str)]
            
            # Update alias map
            if best not in self.alias_map:
                self.alias_map[best] = []
            cur = set(self.alias_map[best])
            added = []
            for a in aliases:
                if a not in cur:
                    self.alias_map[best].append(a)
                    added.append(a)
            if best not in self.key_list:
                self.key_list.append(best)
            if added or best not in cur:
                self._save_alias_map(best)
            
            return best, 0.8, self.alias_map[best]
        except Exception as e:
            logger.error("Fallback match failed: %s", e)
            return None

    async def find_matches(self, query: str, k: int = 5, threshold: float = 0.3) -> List[JobTitleMatch]:
        try:
            clean_q = self._normalize_token(query)
            if not clean_q:
                return []
            
            # Direct
            direct = []
            for title in self.key_list:
                t_low = title.lower()
                score = 0.0
                if clean_q == t_low:
                    score = 1.0
                elif clean_q.replace(" ", "") == t_low.replace(" ", ""):
                    score = 0.9
                elif clean_q in t_low or t_low in clean_q or fuzz.ratio(clean_q, t_low) > 80:
                    score = 0.8
                if score > 0:
                    direct.append((title, score))
            
            matches = sorted(direct, key=lambda x: x[1], reverse=True) if direct else self._embedding_token_fallback(clean_q, k)
            if threshold:
                matches = [(m, s) for m, s in matches if s >= threshold]
            
            if matches:
                best, conf = await self._validate_matches_with_llm(clean_q, matches)
                if best:
                    return [JobTitleMatch(title=best, score=conf, aliases=self.alias_map.get(best, []))]
            
            fallback = await self._get_llm_fallback_match(clean_q)
            if fallback:
                return [JobTitleMatch(title=fallback[0], score=fallback[1], aliases=fallback[2])]
            return []
        except Exception as e:
            logger.error("find_matches error: %s", e)
            return []

def _append_titles(target: List[str], titles: List[str]) -> None:
    seen = {t.lower() for t in target}
    for t in titles:
        if isinstance(t, str) and t.strip() and t.strip().lower() not in seen:
            cleaned = t.strip()
            target.append(cleaned)
            seen.add(cleaned.lower())


def _build_cache_key(user_input: str) -> str:
    norm_words = [stemmer.stem(w.lower()) for w in user_input.split()]
    norm_in = " ".join(norm_words)
    q_hash = hashlib.md5(norm_in.encode("utf-8")).hexdigest()
    return f"ai_job_title:response:{q_hash}"


async def build_job_title_response(matcher: FAISSJobTitleMatcher, user_input: str) -> Dict[str, Any]:
    # Cache
    cache_key = _build_cache_key(user_input)
    try:
        cached = await get_cache(cache_key)
        if cached:
            logger.info("Redis Cache hit")
            return json.loads(cached)
    except Exception as e:
        logger.error(f"Cache error: {e}")

    intents = await matcher.parse_query_intent(user_input)
    response = {column: {"include": [], "exclude": []} for column in JOB_RESPONSE_COLUMNS}
    
    for intent in intents:
        term = intent["contact_job_title"]
        fmt = intent["format"]
        
        # Deterministic lookup: job_function -> job_level -> FAISS embedding
        column, matched_value = matcher.classify_term(term)
        
        if column == "contact_job_function":
            # Matched a job function
            _append_titles(response["contact_job_function"][fmt], [matched_value])
            logger.info("Term '%s' classified as job_function: '%s'", term, matched_value)
        elif column == "contact_job_level":
            # Matched a job level
            _append_titles(response["contact_job_level"][fmt], [matched_value])
            logger.info("Term '%s' classified as job_level: '%s'", term, matched_value)
        else:
            # Fallback to FAISS embedding search for job titles
            matches = await matcher.find_matches(term)
            target = response["contact_job_title"][fmt]
            if not matches:
                _append_titles(target, [term])
            else:
                best = matches[0]
                _append_titles(target, [best.title] + best.aliases)
            logger.info("Term '%s' classified as job_title via embedding search", term)

    try:
        await set_cache(cache_key, json.dumps(response), ttl=CACHE_TTL_SECONDS)
    except Exception:
        pass
    return response

# Standard instance initialization
load_dotenv()
llm_cfg = LLMConfig()
matcher = FAISSJobTitleMatcher(
    alias_map_path=str(CONFIG_DIR),
    model_name=os.getenv("JOBTITLEEMBEDDINGMODEL"),
    llm_config=llm_cfg,
    embedding_bin_path=str(CONFIG_DIR / "job_title_embeddings.bin")
)
