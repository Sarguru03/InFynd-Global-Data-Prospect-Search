"""
AI Subsector Classifier
=======================
A streamlined service that processes JSON input and returns structured filters
for sectors, industries, and other categories using an LLM.
"""

import os
import json
import logging
import difflib
import re
import inspect
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Set
from fuzzywuzzy import fuzz
from collections import defaultdict
from pydantic import BaseModel, Field, validator
from pathlib import Path
from dotenv import find_dotenv, load_dotenv
import asyncio
import traceback
from gensim.models import KeyedVectors
import aiofiles
from langfuse.openai import AsyncOpenAI  # For observability via Langfuse
from src.global_data.AI_SIC_Code.retrieval import (
    get_codes_for_subindustry,
    get_codes_for_industry,
    get_codes_for_sector
)
from src.global_data.AI_SIC_Code.SIC_sematic_fallback import SemanticFallback
from src.utils.sentence_transformer_cache import get_sentence_transformer

MODULE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = MODULE_DIR / "config"
PROMPTS_DIR = MODULE_DIR / "prompts"
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
VALID_FILTER_TYPES = {"sector", "industry", "other"}
VALID_FILTER_FORMATS = {"include", "exclude"}


def _dedupe_preserve_case_insensitive(items: List[str]) -> List[str]:
    """Dedupe strings case-insensitively while preserving order."""
    seen = set()
    output: List[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        normalized = item.strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        output.append(normalized)
    return output

class EmbeddingMatchError(Exception):
    """Custom exception for embedding matching errors."""
    pass


class FAISSMatcher:
    """Handles embedding-based semantic matching for alias maps."""

    def __init__(self, alias_map_path: str, embedding_bin_path: Optional[str] = None):
        self.alias_map_path = alias_map_path
        self.embedding_bin_path = embedding_bin_path or self._infer_default_embedding_path(alias_map_path)

        self.alias_map: Dict[str, List[str]] = {}
        self.key_list: List[str] = []
        self.embedding_metadata: Dict[str, Any] = {}
        self.vector_store: Optional[KeyedVectors] = None
        self.vector_tokens: List[str] = []
        self._vocab_tokens_cache: Optional[List[str]] = None
        self._vocab_simple_cache: Optional[List[Tuple[str, str]]] = None
        self._normalized_token_lookup: Dict[str, str] = {}
        self._alias_value_lookup: Dict[str, str] = {}

        self._load_alias_map()
        self.embedding_metadata = self._load_embedding_metadata()
        self.vector_store = self._load_vector_store()
        self.vector_tokens = list(self.vector_store.key_to_index.keys()) if self.vector_store else []
        self._reset_vocab_cache()
        self._build_normalized_lookup()

    def _infer_default_embedding_path(self, alias_map_path: Optional[str]) -> Optional[str]:
        if not alias_map_path:
            return None
        base_dir = os.path.dirname(alias_map_path)
        stem = Path(alias_map_path).stem
        return os.path.join(base_dir, f"{stem}_embeddings.bin")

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
            raise ValueError("embedding_bin_path must be provided to load embeddings.")
        if not os.path.exists(self.embedding_bin_path):
            raise FileNotFoundError(f"Embedding file not found: {self.embedding_bin_path}")

        logger.info("Loading embedding vectors from %s", self.embedding_bin_path)
        kv = KeyedVectors.load(self.embedding_bin_path, mmap='r')
        try:
            kv.fill_norms()
        except (AttributeError, ValueError):
            pass
        logger.info("Loaded %d embedding vectors (dim=%d)", len(kv.key_to_index), kv.vector_size)
        return kv

    def _reset_vocab_cache(self) -> None:
        self._vocab_tokens_cache = None
        self._vocab_simple_cache = None

    def _reset_normalized_lookups(self) -> None:
        """Initialize (or clear) the normalized lookup dicts."""
        self._normalized_token_lookup = {}
        self._alias_value_lookup = {}

    def _populate_lookup_from_alias_map(self) -> None:
        """
        Populate normalized lookups from alias_map:
        - main token normalizations (plus er/ing variants)
        - alias → token mappings
        """
        for token, values in self.alias_map.items():
            self._add_token_normalizations(token)
            self._add_alias_normalizations(token, values)

    def _add_token_normalizations(self, token: str) -> None:
        """Add normalized token and er/ing variants into _normalized_token_lookup."""
        normalized = self._normalize_token(token)
        if not normalized:
            return

        # Base normalized token
        self._normalized_token_lookup.setdefault(normalized, token)

        # Morphological variants (er <-> ing)
        self._add_er_ing_variants(token)

    def _add_er_ing_variants(self, token: str) -> None:
        """
        Add 'er' ↔ 'ing' variant normalizations:
        - teacher → teaching
        - consulting → consulter (if that pattern exists)
        """
        if token.endswith("er"):
            variant = self._normalize_token(token[:-2] + "ing")
            if variant:
                self._normalized_token_lookup.setdefault(variant, token)
        elif token.endswith("ing"):
            variant = self._normalize_token(token[:-3] + "er")
            if variant:
                self._normalized_token_lookup.setdefault(variant, token)

    def _add_alias_normalizations(self, token: str, values) -> None:
        """
        Add normalized aliases pointing back to the canonical token
        into _alias_value_lookup.
        """
        for alias in values:
            normalized_alias = self._normalize_token(alias)
            if normalized_alias and normalized_alias not in self._alias_value_lookup:
                self._alias_value_lookup[normalized_alias] = token

    def _populate_lookup_from_vector_tokens(self) -> None:
        """
        Extend _normalized_token_lookup using tokens from the vector store,
        without overwriting existing entries.
        """
        if not self.vector_tokens:
            return

        for token in self.vector_tokens:
            normalized = self._normalize_token(token)
            if normalized and normalized not in self._normalized_token_lookup:
                self._normalized_token_lookup[normalized] = token

    def _build_normalized_lookup(self) -> None:
        """Build lookup tables for normalized tokens and alias values."""
        self._reset_normalized_lookups()
        self._populate_lookup_from_alias_map()
        self._populate_lookup_from_vector_tokens()


    @staticmethod
    def _normalize_token(text: str) -> str:
        # Remove all non-alphanumeric characters to handle cases like e-commerce -> ecommerce
        return re.sub(r'[^a-z0-9]', '', str(text).lower())

    def _simple_form(self, token: str) -> str:
        return self._normalize_token(token).replace(" ", "")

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

        tokens = list(self.alias_map.keys())
        if self.vector_store:
            tokens = [*{*tokens, *self.vector_store.key_to_index.keys()}]
        pairs = [(token, self._simple_form(token)) for token in tokens]
        self._vocab_tokens_cache = tokens
        self._vocab_simple_cache = pairs
        return tokens, pairs

    def _load_alias_map(self):
        try:
            if not os.path.exists(self.alias_map_path):
                raise FileNotFoundError(f"Alias map file not found: {self.alias_map_path}")

            with open(self.alias_map_path, 'r', encoding='utf-8') as f:
                self.alias_map = json.load(f)

            if not isinstance(self.alias_map, dict):
                raise ValueError("Alias map must be a dictionary of {alias: [values...]}")

            cleaned = {}
            for key, aliases in self.alias_map.items():
                if not isinstance(key, str) or not isinstance(aliases, list):
                    continue
                value_list = [str(alias).strip() for alias in aliases if isinstance(alias, str) and alias.strip()]
                cleaned[key.strip()] = value_list

            self.alias_map = cleaned
            self.key_list = list(self.alias_map.keys())
            logger.info("Loaded %d keys from alias map", len(self.key_list))
        except Exception as e:
            error_msg = f"Failed to load alias map: {str(e)}"
            logger.error(error_msg)
            raise EmbeddingMatchError(error_msg)

    def _etf_try_direct_token_lookup(
        self,
        kv,
        direct_token: Optional[str],
        topn: int,
    ) -> Optional[List[Tuple[str, float]]]:
        if not direct_token or direct_token not in kv.key_to_index:
            return None

        try:
            return [
                (title, float(score))
                for title, score in kv.most_similar(direct_token, topn=topn)
            ]
        except KeyError:
            return None

    def _etf_try_vector_similarity(
        self,
        kv,
        direct_token: Optional[str],
        normalized_query: str,
        topn: int,
    ) -> List[Tuple[str, float]]:
        try:
            vector_key = direct_token or normalized_query
            vec = kv.get_vector(vector_key)
            results = [
                (title, float(score))
                for title, score in kv.similar_by_vector(vec, topn=topn)
            ]
            return results
        except KeyError:
            return []
        except Exception:
            return []

    def _collect_variant_matches(
        self,
        query_variants: List[str],
        pairs: List[Tuple[str, str]]
    ) -> set:
        seed_tokens: set = set()
        for raw, simp in pairs:
            if any(variant and variant in simp for variant in query_variants):
                seed_tokens.add(raw)
        return seed_tokens

    def _collect_difflib_matches(
        self,
        simple_query: str,
        pairs: List[Tuple[str, str]],
        seed_tokens: set,
        topn: int,
    ) -> None:
        if len(seed_tokens) >= topn:
            return

        simples = [simp for _, simp in pairs]
        close = difflib.get_close_matches(
            simple_query,
            simples,
            n=min(200, len(simples)),
            cutoff=0.72,
        )
        
        if not close:
            return

        lookup = {simp: raw for raw, simp in pairs}
        for candidate in close:
            token = lookup.get(candidate)
            if token:
                seed_tokens.add(token)
            if len(seed_tokens) >= topn * 2:
                break

    def _etf_collect_seed_tokens(
        self,
        simple_query: str,
        pairs: List[Tuple[str, str]],
        topn: int,
    ) -> set:
        query_variants = self._variants(simple_query)
        
        # Variant-based matches
        seed_tokens = self._collect_variant_matches(query_variants, pairs)

        # Fallback: difflib close matches if still not enough seeds
        self._collect_difflib_matches(simple_query, pairs, seed_tokens, topn)

        return seed_tokens

    def _etf_collect_vectors(
        self,
        kv,
        seed_tokens: set,
    ) -> Tuple[List[np.ndarray], List[str]]:
        vecs: List[np.ndarray] = []
        kept_tokens: List[str] = []

        for token in seed_tokens:
            try:
                vecs.append(kv.get_vector(token))
                kept_tokens.append(token)
            except KeyError:
                continue

        return vecs, kept_tokens

    def _etf_expand_with_centroid(
        self,
        kv,
        vecs: List[np.ndarray],
        kept_tokens: List[str],
        topn: int,
    ) -> List[Tuple[str, float]]:
        if not vecs:
            return [(token, 0.75) for token in kept_tokens]

        centroid = np.mean(np.vstack(vecs), axis=0)
        try:
            return [
                (title, float(score))
                for title, score in kv.similar_by_vector(centroid, topn=topn * 2)
            ]
        except Exception:
            return [(token, 0.75) for token in kept_tokens]

    def _etf_build_results(
        self,
        direct_tokens: List[str],
        expanded_with_scores: List[Tuple[str, float]],
        topn: int,
    ) -> List[Tuple[str, float]]:
        results: List[Tuple[str, float]] = []
        seen: set = set()

        # First, seed with direct tokens at fixed score 0.75
        for token in direct_tokens:
            key = token.lower()
            if key in seen:
                continue
            seen.add(key)
            results.append((token, 0.75))
            if len(results) >= topn:
                return results

        # Then, fill with expanded matches
        for token, score in expanded_with_scores:
            key = token.lower()
            if key in seen:
                continue
            seen.add(key)
            results.append((token, float(score)))
            if len(results) >= topn:
                break

        return results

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

        # 1) Try direct token → most_similar
        direct_results = self._etf_try_direct_token_lookup(kv, direct_token, topn)
        if direct_results is not None:
            return direct_results

        # 2) Try vector similarity from direct_token/normalized_query
        vector_results = self._etf_try_vector_similarity(kv, direct_token, normalized_query, topn)
        if vector_results:
            return vector_results

        # 3) Collect seed tokens from variants + close matches
        seed_tokens = self._etf_collect_seed_tokens(simple_query, pairs, topn)
        if not seed_tokens:
            return []

        # 4) Compute vectors/centroid & expanded matches
        direct_tokens = list(seed_tokens)[:topn]
        vecs, kept_tokens = self._etf_collect_vectors(kv, seed_tokens)

        expanded_with_scores: List[Tuple[str, float]] = self._etf_expand_with_centroid(
            kv, vecs, kept_tokens, topn
        )

        # 5) Merge direct tokens + expanded matches into final result
        return self._etf_build_results(direct_tokens, expanded_with_scores, topn)

    def _fbm_add_direct_matches(
        self,
        normalized_query: str,
        matches: List[Tuple[str, float]],
        seen: set,
    ) -> None:
        direct = self._normalized_token_lookup.get(normalized_query)
        if direct and direct not in seen:
            matches.append((direct, 1.0))
            seen.add(direct)

        alias_direct = self._alias_value_lookup.get(normalized_query)
        if alias_direct and alias_direct not in seen:
            matches.append((alias_direct, 0.95))
            seen.add(alias_direct)

    def _fbm_add_title_matches(
        self,
        normalized_query: str,
        matches: List[Tuple[str, float]],
        seen: set,
    ) -> None:
        for title in self.key_list:
            lowered = title.lower()
            if normalized_query == lowered and title not in seen:
                matches.append((title, 0.9))
                seen.add(title)
            elif title not in seen and (
                normalized_query in lowered
                or lowered in normalized_query
                or fuzz.ratio(normalized_query, lowered) > 80
            ):
                matches.append((title, 0.8))
                seen.add(title)

    def _is_prefix_match(self, token: str, lowered_title: str) -> bool:
        if len(token) < 5 or len(lowered_title) < 5:
            return False
        return token.startswith(lowered_title[:5]) or lowered_title.startswith(token[:5])

    def _fbm_add_token_prefix_matches(
        self,
        normalized_query: str,
        matches: List[Tuple[str, float]],
        seen: set,
    ) -> None:
        query_tokens = normalized_query.split()
        if not query_tokens:
            return

        for title in self.key_list:
            if title in seen:
                continue

            lowered = title.lower()
            for token in query_tokens:
                if self._is_prefix_match(token, lowered):
                    matches.append((title, 0.82))
                    seen.add(title)
                    break

    def _fbm_add_alias_lookup_matches(
        self,
        normalized_query: str,
        matches: List[Tuple[str, float]],
        seen: set,
    ) -> None:
        for alias_value, canonical in self._alias_value_lookup.items():
            if canonical in seen:
                continue
            if (
                normalized_query == alias_value
                or normalized_query in alias_value
                or alias_value in normalized_query
                or fuzz.ratio(normalized_query, alias_value) > 80
            ):
                matches.append((canonical, 0.85))
                seen.add(canonical)

    def _fbm_add_embedding_matches(
        self,
        original_query: str,
        top_k: int,
        threshold: Optional[float],
        matches: List[Tuple[str, float]],
        seen: set,
    ) -> None:
        search_pool = len(self.vector_tokens) or len(self.key_list)
        search_k = max(top_k, min(20, search_pool)) if search_pool else top_k

        results = self._embedding_token_fallback(original_query, search_k)
        for title, score in results:
            if title in seen:
                continue
            if threshold is not None and score < threshold:
                continue
            matches.append((title, score))
            seen.add(title)

    def find_best_match(self, query: str, top_k: int = 1, threshold: float = 0.6) -> List[Tuple[str, float]]:
        if not query or not query.strip():
            return []

        original_query = query.strip()
        normalized_query = self._normalize_token(original_query)
        if not normalized_query:
            return []

        matches: List[Tuple[str, float]] = []
        seen: set = set()

        # 1) direct + alias direct
        self._fbm_add_direct_matches(normalized_query, matches, seen)

        # OPTIMIZATION: If we found a direct match (score 1.0) or alias direct match (score 0.95),
        # return immediately without doing expensive embedding/fuzzy searches.
        if matches:
            # Sort by score descending
            matches.sort(key=lambda item: item[1], reverse=True)
            # If the top match is a high-confidence direct match, return it.
            if matches[0][1] >= 0.95:
                return matches[:top_k]

        # 2) titles (exact / contains / fuzzy)
        self._fbm_add_title_matches(normalized_query, matches, seen)

        # 3) token-prefix similarity on titles
        self._fbm_add_token_prefix_matches(normalized_query, matches, seen)

        # 4) alias-value lookup matches
        self._fbm_add_alias_lookup_matches(normalized_query, matches, seen)

        # 5) embedding-based fallback
        self._fbm_add_embedding_matches(original_query, top_k, threshold, matches, seen)

        matches.sort(key=lambda item: item[1], reverse=True)
        return matches[:top_k]

    def get_aliases_for_match(self, matched_alias: str) -> List[str]:
        return self.alias_map.get(matched_alias, [matched_alias])

    def resolve_canonical_key(self, token: str) -> Optional[str]:
        """
        Map any variant (alias value, normalized token, etc.) back to the canonical alias-map key.
        """
        if not isinstance(token, str):
            return None
        if token in self.alias_map:
            return token
        normalized = self._normalize_token(token)
        if not normalized:
            return None
        if normalized in self._alias_value_lookup:
            return self._alias_value_lookup[normalized]
        return self._normalized_token_lookup.get(normalized)

    def add_mapping(self, query: str, aliases: List[str], persist: bool = True) -> None:
        if not query or not aliases:
            return

        cleaned_aliases = _dedupe_preserve_case_insensitive(aliases)
        if not cleaned_aliases:
            return

        self.alias_map[query] = cleaned_aliases
        if query not in self.key_list:
            self.key_list.append(query)

        self._reset_vocab_cache()
        self._build_normalized_lookup()

        if persist:
            self.save_alias_map()

    def save_alias_map(self, file_path: str = None) -> None:
        if file_path is None:
            file_path = self.alias_map_path

        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.alias_map, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Failed to save alias map: {str(e)}")
            raise EmbeddingMatchError(str(e))

def _load_project_env() -> Path:
    """Load the nearest project .env, preferring discovery over fixed cwd assumptions."""
    discovered = find_dotenv(usecwd=True)
    env_path = Path(discovered) if discovered else Path(__file__).resolve().parents[3] / ".env"
    if env_path.exists():
        _load_simple_env_values(env_path)
    else:
        load_dotenv(override=True)
    return env_path


def _load_simple_env_values(env_path: Path) -> None:
    """Fallback parser for plain KEY=value lines when python-dotenv rejects a line."""
    try:
        lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    except Exception as exc:
        logging.getLogger("ai_subsector").warning("Failed to read .env fallback parser: %s", exc)
        return

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]

        os.environ[key] = value


ENV_PATH = _load_project_env()
 
# Set Langfuse env vars explicitly if not present, following AI_Subsector pattern
if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
    val = os.getenv("LANGFUSEPUBLICKEY")
    if val:
        os.environ["LANGFUSE_PUBLIC_KEY"] = val
if not os.environ.get("LANGFUSE_SECRET_KEY"):
    val = os.getenv("LANGFUSESECRETKEY")
    if val:
        os.environ["LANGFUSE_SECRET_KEY"] = val
if not os.environ.get("LANGFUSE_HOST"):
    val = os.getenv("LANGFUSEBASEURL")
    if val:
        os.environ["LANGFUSE_HOST"] = val

# Configure logging
logger = logging.getLogger("ai_subsector")
logger.setLevel(logging.INFO)
logger.propagate = False

# Clear existing handlers
if logger.hasHandlers():
    logger.handlers.clear()

try:
    log_dir = LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # File Handler
    file_handler = logging.FileHandler(log_dir / "subsector.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Stream Handler
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    
except Exception as e:
    # Fallback
    print(f"Failed to configure file logging: {e}")
    logging.basicConfig(level=logging.INFO)

# Configuration
class Config:
    def __init__(self):
        base_config_dir = str(CONFIG_DIR)
        prompts_dir = str(PROMPTS_DIR)
        self.ALIAS_MAP_PATH = os.path.join(base_config_dir, 'alias_map.json')
        self.SIC_CODE_MAP_PATH = os.path.join(base_config_dir, 'new_SIC_hierarchy_mapping.json')
        self.DIRECTORY_ALIAS_MAP_PATH = os.path.join(base_config_dir, 'directory_code_alias_map.json')
        self.SECTORS_PATH = os.path.join(base_config_dir, 'sectors.json')
        self.INDUSTRIES_PATH = os.path.join(base_config_dir, 'industries.json')
        self.SUBINDUSTRY_MAP_PATH = os.path.join(base_config_dir, 'subindustry_map.json')
        self.SIC_PROMPT_PATH = os.path.join(prompts_dir, 'SIC_Sector_2digit_identifier.jinja2')
        self.DIRECTORY_IDENTIFIER_PROMPT_PATH = os.path.join(prompts_dir, 'sector_industry_identifier.jinja2')
        self.DIRECTORY_FALLBACK_PROMPT_PATH = os.path.join(prompts_dir, 'directory_fallback_mapping_prompt.jinja2')
        self.DIRECTORY_ALL_CODES_PATH = os.path.join(base_config_dir, 'directory_all_codes.json')
        self.DIRECTORY_EMBEDDING_CACHE_PATH = os.path.join(base_config_dir, 'industry_embeddings.json')
        self.INVERTED_INDEX_PATH = os.path.join(base_config_dir, 'sic_inverted_index.json')
        self.SIC_INVERTED_INDEX_PATH = os.path.join(base_config_dir, 'sic_inverted_index.json')

        self.SUBSECTOR_EMBEDDING_BIN_PATH = os.getenv(
            "EXPERIAN_SUBSECTOR_EMBEDDING_BIN_PATH",
            os.path.join(base_config_dir, 'alias_map_embeddings.bin')
        )
        self.DIRECTORY_EMBEDDING_BIN_PATH = os.getenv(
            "EXPERIAN_DIRECTORY_EMBEDDING_BIN_PATH",
            os.path.join(base_config_dir, 'directory_code_alias_map_embeddings.bin')
        )

        # Required environment variables
        self.API_KEY = (
            os.getenv("OPENAIAPIKEY")
            or os.getenv("OPENAI_API_KEY")
            or "dummy-key"
        ).strip()
            
        # Optional environment variables with defaults
        self.MODEL_NAME = os.getenv("LLMMODEL") or "gpt-4.1-mini"

        self.FALLBACK_LLM_MODEL = os.getenv("FALLBACKLLMMODEL") or "gpt-4.1"

        self.API_BASE_URL = os.getenv("LLMAPIURL") or "https://api.openai.com/v1/chat/completions"
        self.DIRECTORY_QUERY_EMBED_MODEL = os.getenv(
            "DIRECTORY_QUERY_EMBED_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
        
        self.TIMEOUT = int(os.getenv("REQUESTTIMEOUT", "120"))
        self.MAX_TOKENS = int(os.getenv("MAXTOKENS", "2000"))

# Data Models
class FilterItem(BaseModel):
    """Represents a single filter item in the response."""
    type: str = Field(..., description="Type of filter: 'sector', 'industry', or 'other'")
    value: str = Field(..., description="The actual value of the filter")
    format: str = Field(..., description="Either 'include' or 'exclude'")

    @validator('type')
    def validate_type(cls, v):
        if v not in VALID_FILTER_TYPES:
            raise ValueError("type must be 'sector', 'industry', or 'other'")
        return v

    @validator('format')
    def validate_format(cls, v):
        if v not in VALID_FILTER_FORMATS:
            raise ValueError("format must be 'include' or 'exclude'")
        return v

class LLMClient:
    """Handles communication with the LLM API."""
    json_init = "```json"
    json_end = "```"
    FALLBACK_TOP_K = 50
    SEMANTIC_THRESHOLD = 0.5
    FALLBACK_DIRECT_RETURN_LIMIT = 20
    FALLBACK_LLM_TOP_CANDIDATES = 30
    FALLBACK_QUERY_PREVIEW_CHARS = 120
    FALLBACK_CANDIDATE_PREVIEW_COUNT = 5
    def __init__(
        self,
        config: Optional[Config] = None,
        faiss_matcher: Optional[FAISSMatcher] = None,
        directory_query_embedder: Optional[Any] = None,
    ):
        """Initialize the LLM client."""
        self.config = config or Config()
        self.client = None

        # Load SIC mapping data
        self.sic_mapping = self._load_sic_mapping(self.config.SIC_CODE_MAP_PATH)
        (
            self.sic_sector_index,
            self.sic_2digit_index,
            self.sic_4digit_index,
            self.sic_sector_values,
            self.sic_2digit_values,
            self.sic_3digit_hierarchy_index,
            self.sic_4digit_hierarchy_index
        ) = self._index_sic_mapping(self.sic_mapping)

        self.directory_sectors = self._load_string_list_file(self.config.SECTORS_PATH)
        self.directory_industries = self._load_string_list_file(self.config.INDUSTRIES_PATH)
        self.directory_subindustry_map = self._load_directory_subindustry_map(self.config.SUBINDUSTRY_MAP_PATH)
        self.directory_alias_map_cache = self._load_directory_alias_map_cache()

        # Prepare prompt template
        self.sic_prompt_template = self._load_sic_prompt()
        self.directory_identifier_prompt_template = self._load_directory_identifier_prompt()
        self.directory_fallback_template = self._load_template(self.config.DIRECTORY_FALLBACK_PROMPT_PATH)
        self.directory_query_embedder = directory_query_embedder
        self._local_sentence_embed_model = None

        # Initialize embedding matchers
        self.faiss_matcher: Optional[FAISSMatcher] = None
        self.sic_matcher: Optional[FAISSMatcher] = None
        self.directory_matcher: Optional[FAISSMatcher] = None
        self.inverted_index = self._load_inverted_index()
        try:
            self.sic_inverted_index = self._load_json_file(self.config.SIC_INVERTED_INDEX_PATH)
        except Exception as e:
            logger.warning("Failed to load sic_inverted_index: %s", e)
            self.sic_inverted_index = {}

        try:
            if os.path.exists(self.config.ALIAS_MAP_PATH):
                self.faiss_matcher = FAISSMatcher(
                    self.config.ALIAS_MAP_PATH,
                    embedding_bin_path=self.config.SUBSECTOR_EMBEDDING_BIN_PATH
                )
                logger.info("Initialized subsector embedding matcher")
        except Exception as exc:
            logger.warning(f"Failed to initialize subsector matcher: {exc}")
            self.faiss_matcher = None

        self.sic_matcher = None

        try:
            if os.path.exists(self.config.DIRECTORY_ALIAS_MAP_PATH):
                self.directory_matcher = FAISSMatcher(
                    self.config.DIRECTORY_ALIAS_MAP_PATH,
                    embedding_bin_path=self.config.DIRECTORY_EMBEDDING_BIN_PATH
                )
                logger.info("Initialized directory embedding matcher")
        except Exception as exc:
            logger.warning(f"Failed to initialize directory matcher: {exc}")
            self.directory_matcher = None

        # Refresh directory alias cache after matcher initialization (if available).
        self.directory_alias_map_cache = self._load_directory_alias_map_cache()

        # Initialize fallback candidate sets once.
        self.directory_code_values = self._load_directory_code_values_sync()
        self.SIC_5Digit_Code_values = self._load_SIC_5Digit_Code_values()
        self.directory_semantic_fallback = self._build_directory_semantic_fallback()

    def _load_sic_mapping(self, path: str) -> List[Dict[str, str]]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("SIC mapping must be a list")
            return data
        except Exception as exc:
            logger.error(f"Failed to load SIC mapping from {path}: {exc}")
            return []

    def _index_sic_mapping(
        self,
        mapping: List[Dict[str, str]]
    ) -> Tuple[
        Dict[str, List[Dict[str, str]]],
        Dict[str, List[Dict[str, str]]],
        Dict[str, Dict[str, str]],
        List[str],
        List[str],
        Dict[str, List[Dict[str, str]]],
        Dict[str, List[Dict[str, str]]],
    ]:
        sector_index: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        two_digit_index: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        five_digit_index: Dict[str, Dict[str, str]] = {}
        three_digit_hierarchy_index: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        four_digit_hierarchy_index: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        sector_values: Set[str] = set()
        two_digit_values: Set[str] = set()

        for entry in mapping:
            try:
                if not isinstance(entry, dict):
                    continue
                sector_code = str(entry.get("SIC_Sector_Code", "")).upper().strip()
                sector_desc = entry.get("SIC_Sector_Description", "").strip()
                two_code = str(entry.get("SIC_2Digit_Code", "")).strip()
                two_desc = entry.get("SIC_2Digit_Description", "").strip()
                three_code = str(entry.get("SIC_3Digit_Code", "")).strip()
                four_code = str(entry.get("SIC_4Digit_Code", "")).strip()
                five_code = str(entry.get("SIC_5Digit_Code", "")).strip()
                five_desc = str(entry.get("SIC_5Digit_Description", "")).strip()

                if sector_code:
                    sector_index[sector_code].append(entry)
                    if sector_desc:
                        sector_values.add(f"{sector_code} - {sector_desc}")
                if two_code:
                    two_digit_index[two_code].append(entry)
                    if two_desc:
                        two_digit_values.add(f"{two_code} - {two_desc}")
                if five_code:
                    five_digit_index[five_code] = entry
                    if five_desc:
                        if three_code:
                            three_digit_hierarchy_index[three_code].append(entry)
                        if four_code:
                            four_digit_hierarchy_index[four_code].append(entry)
            except Exception as exc:
                logger.warning(f"Skipping invalid SIC mapping entry: {exc}")
                continue

        return (
            sector_index,
            two_digit_index,
            five_digit_index,
            sorted(sector_values),
            sorted(two_digit_values),
            three_digit_hierarchy_index,
            four_digit_hierarchy_index,
        )

    def _load_sic_prompt(self) -> str:
        try:
            with open(self.config.SIC_PROMPT_PATH, "r", encoding="utf-8") as f:
                template = f.read()
            return template.format(
                SIC_Sector_Code=json.dumps(self.sic_sector_values, ensure_ascii=False),
                SIC_2Digit_Code=json.dumps(self.sic_2digit_values, ensure_ascii=False)
            )
        except Exception as exc:
            logger.error(f"Failed to load SIC identification prompt: {exc}")
            return ""

    def _load_template(self, path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as exc:
            logger.error(f"Failed to load template {path}: {exc}")
            return ""

    def _load_string_list_file(self, path: str) -> List[str]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                return []
            return [str(item).strip() for item in data if isinstance(item, str) and str(item).strip()]
        except Exception as exc:
            logger.warning("Failed to load list file '%s': %s", path, exc)
            return []

    def _load_directory_subindustry_map(self, path: str) -> List[Dict[str, str]]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                return []
            rows: List[Dict[str, str]] = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                sector = str(item.get("sector", "")).strip()
                industry = str(item.get("industry", "")).strip()
                sub_industry = str(
                    item.get("sub_industry")
                    or item.get("subindustry")
                    or item.get("subIndustry")
                    or ""
                ).strip()
                if sector and industry and sub_industry:
                    rows.append(
                        {
                            "sector": sector,
                            "industry": industry,
                            "sub_industry": sub_industry,
                        }
                    )
            return rows
        except Exception as exc:
            logger.warning("Failed to load subindustry map '%s': %s", path, exc)
            return []

    def _load_directory_alias_map_cache(self) -> Dict[str, List[str]]:
        # Prefer matcher alias map if available (includes live updates).
        directory_matcher = getattr(self, "directory_matcher", None)
        if directory_matcher and hasattr(directory_matcher, "alias_map"):
            alias_map = getattr(directory_matcher, "alias_map", {})
            if isinstance(alias_map, dict) and alias_map:
                return {
                    str(k).strip(): [
                        str(v).strip() for v in values
                        if isinstance(v, str) and str(v).strip()
                    ]
                    for k, values in alias_map.items()
                    if isinstance(k, str) and isinstance(values, list)
                }

        try:
            with open(self.config.DIRECTORY_ALIAS_MAP_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return {}
            return {
                str(k).strip(): [
                    str(v).strip() for v in values
                    if isinstance(v, str) and str(v).strip()
                ]
                for k, values in data.items()
                if isinstance(k, str) and isinstance(values, list)
            }
        except Exception as exc:
            logger.warning("Failed to load directory alias map cache: %s", exc)
            return {}

    def _load_directory_identifier_prompt(self) -> str:
        template = self._load_template(self.config.DIRECTORY_IDENTIFIER_PROMPT_PATH)
        if not template:
            return ""
        try:
            return template.format(
                sectors=json.dumps(self.directory_sectors, ensure_ascii=False),
                industries=json.dumps(self.directory_industries, ensure_ascii=False),
            )
        except Exception as exc:
            logger.warning("Failed to format directory identifier prompt: %s", exc)
            return template

    def _load_inverted_index(self) -> Dict[str, Any]:
        """Load the inverted index for directory code retrieval."""
        try:
            with open(self.config.INVERTED_INDEX_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.warning("Inverted index is not a dictionary.")
                return {}
            logger.info(f"Loaded inverted index with {len(data)} codes.")
            return data
        except Exception as exc:
            logger.error(f"Failed to load inverted index from {self.config.INVERTED_INDEX_PATH}: {exc}")
            return {}

    def _build_directory_semantic_fallback(self) -> Optional[SemanticFallback]:
        cache_path = getattr(self.config, "DIRECTORY_EMBEDDING_CACHE_PATH", "")
        if not cache_path:
            logger.warning("Directory embedding cache path is not configured")
            return None

        if not os.path.exists(cache_path):
            logger.warning("Directory embedding cache not found at %s", cache_path)
            return None

        try:
            fallback = SemanticFallback(cache_path)
            logger.info(
                "Initialized directory semantic fallback (values=%d, dim=%d)",
                len(fallback.industry_values),
                fallback.get_embedding_dimension(),
            )
            return fallback
        except Exception as exc:
            logger.warning("Failed to initialize directory semantic fallback: %s", exc)
            return None

    def _parse_directory_code_entries(self, codes_path: str) -> List[str]:
        """Read the directory-codes JSON and return 'code - description' strings."""
        try:
            with open(codes_path, "r", encoding="utf-8") as f:
                rows = json.load(f)
        except Exception as exc:
            logger.warning("Failed to load directory codes for fallback matcher: %s", exc)
            return []

        if not isinstance(rows, list):
            return []

        values: List[str] = []
        for item in rows:
            if not isinstance(item, dict):
                continue
            code = str(item.get("code", "")).strip()
            desc = str(item.get("description", "")).strip()
            if code and desc:
                values.append(f"{code} - {desc}")
        return values

    def _collect_alias_map_values(self) -> List[str]:
        """Collect string aliases from the directory matcher's alias map."""
        if not self.directory_matcher or not hasattr(self.directory_matcher, "alias_map"):
            return []

        values: List[str] = []
        for aliases in self.directory_matcher.alias_map.values():
            for alias in aliases:
                if isinstance(alias, str) and alias.strip():
                    values.append(alias.strip())
        return values

    def _load_directory_code_values_sync(self) -> List[str]:
        codes_path = getattr(self.config, "DIRECTORY_ALL_CODES_PATH", "")

        values: List[str] = []
        if codes_path and os.path.exists(codes_path):
            values = self._parse_directory_code_entries(codes_path)

        if not values:
            values = self._collect_alias_map_values()

        return _dedupe_preserve_case_insensitive(values)

    def _load_SIC_5Digit_Code_values(self) -> List[str]:
        values = [
            f"{str(entry.get('SIC_5Digit_Code', '')).strip()} - {str(entry.get('SIC_5Digit_Description', '')).strip()}"
            for entry in self.sic_mapping
            if str(entry.get("SIC_5Digit_Code", "")).strip()
            and str(entry.get("SIC_5Digit_Description", "")).strip()
        ]
        return _dedupe_preserve_case_insensitive(values)

    def _fallback_short_query(self, query: str) -> str:
        text = re.sub(r"\s+", " ", str(query or "")).strip()
        if len(text) <= self.FALLBACK_QUERY_PREVIEW_CHARS:
            return text
        return text[: self.FALLBACK_QUERY_PREVIEW_CHARS].rstrip() + "..."

    def _fallback_candidate_preview(
        self,
        candidates: List[Tuple[str, float]],
    ) -> str:
        if not candidates:
            return "[]"
        sample = candidates[: self.FALLBACK_CANDIDATE_PREVIEW_COUNT]
        preview = [f"{value} ({score:.3f})" for value, score in sample]
        suffix = "..." if len(candidates) > len(sample) else ""
        return "[" + " | ".join(preview) + "]" + suffix

    def _log_fallback_stage(
        self,
        flow: str,
        stage: str,
        query: str,
        level: str = "info",
        **meta: Any,
    ) -> None:
        parts = [f"[FALLBACK][{flow}] stage={stage}"]
        short_query = self._fallback_short_query(query)
        if short_query:
            parts.append(f"query='{short_query}'")
        if meta:
            for key, value in meta.items():
                parts.append(f"{key}={value}")
        message = " | ".join(parts)
        log_fn = getattr(logger, level, logger.info)
        log_fn(message)

    def _coerce_query_embedding(self, embedding: Any) -> Optional[np.ndarray]:
        if embedding is None:
            return None
        try:
            arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
        except Exception:
            return None
        if arr.size == 0:
            return None
        return arr

    def _select_directory_embed_model_name(self) -> str:
        fallback = getattr(self, "directory_semantic_fallback", None)
        if fallback:
            metadata = fallback.get_metadata() or {}
            cached_model = str(metadata.get("model_name", "")).strip()
            if cached_model:
                return cached_model
        return self.config.DIRECTORY_QUERY_EMBED_MODEL

    def _get_local_sentence_embed_model(self):
        if self._local_sentence_embed_model is not None:
            return self._local_sentence_embed_model

        model_name = self._select_directory_embed_model_name()
        try:
            self._local_sentence_embed_model = get_sentence_transformer(
                model_name,
                local_files_only=True,
            )
            logger.info("Initialized local query embedding model: %s", model_name)
        except Exception as exc:
            logger.warning("Failed to initialize local query embedding model '%s': %s", model_name, exc)
            self._local_sentence_embed_model = None
        return self._local_sentence_embed_model

    async def _compute_query_embedding_with_custom(self, query: str) -> Optional[np.ndarray]:
        embedder = self.directory_query_embedder
        if not callable(embedder):
            return None

        try:
            value = embedder(query)
            if inspect.isawaitable(value):
                value = await value
            return self._coerce_query_embedding(value)
        except Exception as exc:
            logger.warning("Custom directory query embedder failed for '%s': %s", query, exc)
            return None

    def _compute_query_embedding_with_local_model(self, query: str) -> Optional[np.ndarray]:
        model = self._get_local_sentence_embed_model()
        if model is None:
            return None
        try:
            value = model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )[0]
            return self._coerce_query_embedding(value)
        except Exception as exc:
            logger.warning("Local query embedding failed for '%s': %s", query, exc)
            return None

    async def _get_directory_query_embedding(self, query: str) -> Optional[np.ndarray]:
        search_query = (query or "").strip()
        if not search_query:
            return None

        custom_embedding = await self._compute_query_embedding_with_custom(search_query)
        if custom_embedding is not None:
            return custom_embedding

        return self._compute_query_embedding_with_local_model(search_query)

    async def _semantic_find_candidates(
        self,
        fallback: Optional[SemanticFallback],
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[Tuple[str, float]]:
        if not fallback:
            return []

        query_embedding = await self._get_directory_query_embedding(query)
        if query_embedding is None:
            return []

        search_k = top_k or self.FALLBACK_TOP_K
        search_threshold = self.SEMANTIC_THRESHOLD if threshold is None else threshold
        try:
            return fallback.search(
                query_embedding=query_embedding,
                top_k=search_k,
                threshold=search_threshold,
            )
        except Exception as exc:
            logger.warning("Semantic fallback search failed for '%s': %s", query, exc)
            return []

    def _extract_candidate_strings(self, llm_text: str) -> List[str]:
        text = (llm_text or "").strip()
        if not text:
            return []

        if self.json_init in text:
            text = text.split(self.json_init, 1)[1].split(self.json_end, 1)[0].strip()
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0].strip()

        upper = text.upper()
        if upper == "NO_MATCH" or text == "[]":
            return []

        try:
            parsed = json.loads(text)
            if isinstance(parsed, str):
                parsed = [parsed]
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if isinstance(x, str) and str(x).strip()]
        except Exception:
            pass

        parts = re.split(r"[\n,]+", text)
        cleaned_parts: List[str] = []
        for part in parts:
            cleaned = re.sub(r"^\s*\d+[\).\-\s]+", "", part).strip()
            if cleaned:
                cleaned_parts.append(cleaned)
        return cleaned_parts

    def _validate_candidate_selection(
        self,
        selected_values: List[str],
        allowed_values: List[str],
    ) -> List[str]:
        if not selected_values:
            return []

        lookup = {value.lower(): value for value in allowed_values}
        output: List[str] = []
        seen = set()

        for selected in selected_values:
            direct = lookup.get(selected.lower())
            if direct and direct.lower() not in seen:
                seen.add(direct.lower())
                output.append(direct)
                continue

            normalized = re.sub(r"\s+", " ", selected).strip().lower()
            for allowed in allowed_values:
                allowed_norm = re.sub(r"\s+", " ", allowed).strip().lower()
                if normalized == allowed_norm:
                    key = allowed.lower()
                    if key not in seen:
                        seen.add(key)
                        output.append(allowed)
                    break

        return output

    def _fallback_from_high_confidence_candidates(
        self,
        candidates: List[Tuple[str, float]],
    ) -> List[str]:
        high_conf = [value for value, score in candidates if score >= 0.5]
        if high_conf:
            return high_conf[:10]
        return [value for value, _ in candidates[:10]]

    async def _llm_refine_candidates(
        self,
        query: str,
        candidate_values: List[str],
        taxonomy_label: str,
        model_name: Optional[str] = None,
    ) -> List[str]:
        if not candidate_values:
            return []

        limited_candidates = candidate_values[: self.FALLBACK_LLM_TOP_CANDIDATES]
        self._log_fallback_stage(
            flow=taxonomy_label,
            stage="llm_refine_start",
            query=query,
            candidate_count=len(candidate_values),
            sent_to_llm=len(limited_candidates),
            model=model_name or self.config.FALLBACK_LLM_MODEL,
        )
        list_text = "\n".join(limited_candidates)
        system_prompt = (
            f"You map user queries to {taxonomy_label} values.\n"
            "Return ONLY a JSON array of exact values selected from the provided candidate list.\n"
            "Do not invent values.\n"
            "If none match, return []."
        )
        user_prompt = (
            f'User query: "{query}"\n\n'
            "Candidates:\n"
            f"{list_text}\n\n"
            "Select all relevant candidates and return them as a JSON array."
        )

        try:
            response = await self._make_llm_request(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model_name=model_name or self.config.FALLBACK_LLM_MODEL,
            )
            content = self._extract_llm_content(response)
            parsed = self._extract_candidate_strings(content)
            validated = self._validate_candidate_selection(parsed, limited_candidates)
            self._log_fallback_stage(
                flow=taxonomy_label,
                stage="llm_refine_done",
                query=query,
                raw_selected=len(parsed),
                validated_selected=len(validated),
            )
            return validated
        except Exception as exc:
            self._log_fallback_stage(
                flow=taxonomy_label,
                stage="llm_refine_error",
                query=query,
                level="warning",
                error=str(exc),
            )
            return []
    
    async def classify_prompt(self, prompt: str) -> List[Dict[str, Dict[str, List[str]]]]:
        """Classify user input into SIC codes and directory codes."""
        logger.info("classify_prompt invoked with prompt='%s'", prompt)
        sic_items = await self._identify_sic_codes(prompt)
        sic_items = self._merge_explicit_sic_prefix_items(
            sic_items,
            self._extract_explicit_sic_prefix_items(prompt),
        )
        sic_items = self._filter_inferred_sic_code_items(sic_items, prompt)
        logger.debug("Initial SIC items from LLM: %s", sic_items)

        accumulator = self._create_accumulator()
        raw_prompt = prompt.strip()
        # Use directory identifier as a helper to find sectors/industries for SIC fallback
        identified_directory_items = await self._identify_directory_keywords(raw_prompt)

        fallback_sic_keywords: List[Tuple[str, str]] = []
        
        if not sic_items:
            logger.info("No SIC items returned, seeding fallback with raw prompt")
            if identified_directory_items:
                fallback_sic_keywords.extend(
                    self._directory_items_to_keyword_pairs(identified_directory_items)
                )
            elif raw_prompt:
                fallback_sic_keywords.append((raw_prompt, "include"))
        else:
            processed = self._process_sic_items(sic_items, accumulator)
            logger.debug("Processed SIC items -> fallback: %s", processed["fallback_sic"])
            fallback_sic_keywords.extend(processed["fallback_sic"])

        fallback_sic_keywords = self._dedupe_keyword_pairs(fallback_sic_keywords)

        if fallback_sic_keywords:
            logger.info("Augmenting SIC with fallback keywords: %s", fallback_sic_keywords)
            await self._augment_sic_with_fallback(accumulator, fallback_sic_keywords)

        result = self._finalize_accumulator(accumulator)
        logger.info("Final accumulator result: %s", result)
        return [result]

    async def _identify_sic_codes(self, user_input: str) -> List[Dict[str, str]]:
        if not self.sic_prompt_template:
            return []
        try:
            response = await self._make_llm_request(
                system_prompt=self.sic_prompt_template,
                user_prompt=user_input,
                model_name=self.config.MODEL_NAME
            )
            content = response.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
            if not content:
                return []
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                parsed = [parsed]
            return [item for item in parsed if isinstance(item, dict)]
        except Exception as exc:
            logger.warning(f"Failed to parse SIC identification response: {exc}")
            return []

    def _extract_explicit_sic_prefix_items(self, user_input: str) -> List[Dict[str, str]]:
        text = str(user_input or "")
        if not text.strip():
            return []

        patterns = [
            re.compile(
                r"\b(?:sic|standard\s+industrial\s+classification)(?:\s+(?:code|codes))?\D{0,20}(\d{3,5})\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(\d{3,5})\s*(?:digit|digits)?\s*(?:sic|standard\s+industrial\s+classification)(?:\s+(?:code|codes))?\b",
                re.IGNORECASE,
            ),
        ]
        items: List[Dict[str, str]] = []
        seen: Set[Tuple[str, str, str]] = set()

        def add_code(code: str, start_index: int) -> None:
            item_type_by_length = {
                3: "SIC_3Digit_Code",
                4: "SIC_4Digit_Code",
                5: "SIC_5Digit_Code",
            }
            item_type = item_type_by_length.get(len(code))
            if not item_type:
                return
            prefix = text[max(0, start_index - 40):start_index].lower()
            fmt = "exclude" if re.search(r"\b(exclude|excluding|excluded|avoid|without|except|remove|not)\b", prefix) else "include"
            key = (item_type, code, fmt)
            if key in seen:
                return
            seen.add(key)
            items.append({"type": item_type, "value": code, "format": fmt})

        for pattern in patterns:
            for match in pattern.finditer(text):
                add_code(match.group(1), match.start(1))

        if re.search(r"\b(?:sic|standard\s+industrial\s+classification)\b", text, re.IGNORECASE):
            for match in re.finditer(r"\b(\d{3,5})\b", text):
                add_code(match.group(1), match.start(1))
        elif re.fullmatch(r"\s*\d{5}\s*", text):
            match = re.search(r"\d{5}", text)
            if match:
                add_code(match.group(0), match.start())

        return items

    def _merge_explicit_sic_prefix_items(
        self,
        llm_items: List[Dict[str, str]],
        explicit_items: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        if not explicit_items:
            return llm_items

        explicit_codes = {
            str(item.get("value", "")).strip()
            for item in explicit_items
            if str(item.get("value", "")).strip()
        }
        merged: List[Dict[str, str]] = []
        seen: Set[Tuple[str, str, str]] = set()

        for item in explicit_items + list(llm_items or []):
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type", "")).strip()
            value = str(item.get("value", "")).strip()
            fmt = self._normalize_format(item.get("format"))
            if not item_type or not value:
                continue
            if (
                item_type.upper() == "SIC_5DIGIT_CODE"
                and value in explicit_codes
                and len(value) in {3, 4}
            ):
                continue
            key = (item_type.upper(), value, fmt)
            if key in seen:
                continue
            seen.add(key)
            merged.append({"type": item_type, "value": value, "format": fmt})

        return merged

    def _filter_inferred_sic_code_items(
        self,
        items: List[Dict[str, str]],
        user_input: str,
    ) -> List[Dict[str, str]]:
        text = str(user_input or "")
        filtered: List[Dict[str, str]] = []

        for item in items or []:
            if not isinstance(item, dict):
                continue

            item_type = str(item.get("type", "")).strip().upper()
            value = str(item.get("value", "")).strip()

            if item_type in {"SIC_3DIGIT_CODE", "SIC_4DIGIT_CODE", "SIC_5DIGIT_CODE"}:
                code = value.split("-", 1)[0].strip()
                if not code or not re.search(rf"\b{re.escape(code)}\b", text):
                    logger.info(
                        "Ignoring inferred SIC code not present in user input: type=%s value=%r",
                        item_type,
                        value,
                    )
                    continue

            filtered.append(item)

        return filtered

    def _directory_items_to_keyword_pairs(
        self,
        items: List[Dict[str, str]],
    ) -> List[Tuple[str, str]]:
        output: List[Tuple[str, str]] = []
        ignored_values = {"sic", "uksic", "uksic07", "sic code", "sic codes"}
        for item in items:
            if not isinstance(item, dict):
                continue
            value = str(item.get("value", "")).strip()
            if not value:
                continue
            if value.lower() in ignored_values:
                continue
            fmt = self._normalize_format(item.get("format"))
            output.append((value, fmt))
        return self._dedupe_keyword_pairs(output)

    @staticmethod
    def _normalize_lookup_key(text: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(text or "").lower())

    def _resolve_option_from_list(self, value: str, options: List[str]) -> Optional[str]:
        value_clean = str(value or "").strip()
        if not value_clean or not options:
            return None

        direct = {opt.lower(): opt for opt in options if isinstance(opt, str)}
        value_lower = value_clean.lower()
        if value_lower in direct:
            return direct[value_lower]

        normalized = self._normalize_lookup_key(value_clean)
        if normalized:
            for opt in options:
                if self._normalize_lookup_key(opt) == normalized:
                    return opt

        best_score = 0
        best_match: Optional[str] = None
        for opt in options:
            score = fuzz.ratio(value_lower, str(opt).lower())
            if score > best_score:
                best_score = score
                best_match = opt
        if best_score >= 90:
            return best_match
        return None

    def _resolve_subindustry_by_tokens(self, value: str, options: List[str]) -> Optional[str]:
        value_clean = str(value or "").strip()
        if not value_clean or not options:
            return None

        query_tokens = re.findall(r"[a-z0-9]+", value_clean.lower())
        if not query_tokens:
            return None

        best_match: Optional[str] = None
        best_score = 0
        for opt in options:
            opt_tokens = re.findall(r"[a-z0-9]+", str(opt).lower())
            if not opt_tokens:
                continue

            score = 0
            for query_token in query_tokens:
                query_norm = self._normalize_match_token(query_token)
                for opt_token in opt_tokens:
                    opt_norm = self._normalize_match_token(opt_token)
                    if query_norm and query_norm == opt_norm:
                        score += 100
                        break
                    if query_norm and opt_norm and (query_norm in opt_norm or opt_norm in query_norm):
                        score += 90
                        break

            if score > best_score or (
                score == best_score
                and best_match
                and len(str(opt)) < len(best_match)
            ):
                best_score = score
                best_match = opt

        if best_score >= 90:
            return best_match
        return None

    def _get_codes_by_sic_description(self, query: str) -> List[str]:
        query_clean = str(query or "").strip()
        if not query_clean:
            return []

        query_tokens = [
            token for token in re.findall(r"[a-z0-9]+", query_clean.lower())
            if len(token) > 2 and token not in {"sic", "uksic", "code", "codes"}
        ]
        if not query_tokens:
            return []

        prefix_results: List[str] = []
        contains_results: List[str] = []
        seen_codes: Set[str] = set()
        for code, data in self.sic_inverted_index.items():
            description = str(data.get("description", "")).strip()
            if not description:
                continue
            value = f"{code} - {description}"
            description_lower = description.lower()
            for token in query_tokens:
                token_norm = self._normalize_match_token(token)
                first_description_token = next(iter(re.findall(r"[a-z0-9]+", description_lower)), "")
                first_description_norm = self._normalize_match_token(first_description_token)
                if token_norm and token_norm == first_description_norm:
                    if code not in seen_codes:
                        seen_codes.add(code)
                        prefix_results.append(value)
                    break
                if self._token_matches_description(token, description):
                    if code not in seen_codes:
                        seen_codes.add(code)
                        contains_results.append(value)
                    break

        return prefix_results or contains_results

    def _collect_subindustries_from_match(
        self,
        item_type: str,
        matched_value: str,
    ) -> List[str]:
        subindustries: List[str] = []
        for row in self.directory_subindustry_map:
            if (item_type == "sector" and row["sector"].lower() == matched_value.lower()) or (item_type == "industry" and row["industry"].lower() == matched_value.lower()):
                subindustries.append(row["sub_industry"])
        return _dedupe_preserve_case_insensitive(subindustries)

    def _resolve_directory_codes_for_subindustries(
        self,
        subindustries: List[str],
        parent_industry: Optional[str] = None
    ) -> List[str]:
        if not subindustries or not getattr(self, "inverted_index", None):
            return []

        directory_codes: List[str] = []
        for sub in subindustries:
            sub = sub.strip()
            # 1. Try primary only
            matches = get_codes_for_subindustry(sub, self.inverted_index, include_secondary=False)
            
            # 2. Try with secondary codes included
            if not matches:
                logger.debug(f"Fallback: Searching secondary codes for subindustry '{sub}'")
                matches = get_codes_for_subindustry(sub, self.inverted_index, include_secondary=True)
                
            # 3. Fallback to parent industry
            if not matches and parent_industry:
                logger.debug(f"Fallback: Searching parent industry '{parent_industry}' for subindustry '{sub}'")
                matches = get_codes_for_industry(parent_industry, self.inverted_index)

            for m in matches:
                code_desc = f"{m['code']} - {m['description']}"
                directory_codes.append(code_desc)

        return _dedupe_preserve_case_insensitive(directory_codes)

    def _get_option_pool(
        self,
        item_type: str,
        sectors_from_map: List[str],
        industries_from_map: List[str],
    ) -> List[str]:
        """Return the appropriate sector/industry option pool with fallback."""
        if item_type == "sector":
            return self.directory_sectors or sectors_from_map
        return self.directory_industries or industries_from_map

    def _process_single_directory_item(
        self,
        item: Dict[str, str],
        accumulator: Dict[str, Dict[str, Set[str]]],
        sectors_from_map: List[str],
        industries_from_map: List[str],
    ) -> Optional[Tuple[str, str]]:
        """
        Process one directory item using the new inverted index.
        Returns a keyword pair for the embedding fallback flow if no immediate codes were found.
        """
        item_type = str(item.get("type", "other")).strip().lower()
        value = str(item.get("value", "")).strip()
        fmt = self._normalize_format(item.get("format"))

        if not value:
            return None

        if item_type not in {"sector", "industry"}:
            return (value, fmt)

        option_pool = self._get_option_pool(item_type, sectors_from_map, industries_from_map)
        matched_value = self._resolve_option_from_list(value, option_pool)
        if not matched_value:
            return (value, fmt)

        directory_codes: List[str] = []

        if item_type == "sector":
            matches = get_codes_for_sector(matched_value, self.inverted_index)
            directory_codes = [f"{m['code']} - {m['description']}" for m in matches]
        elif item_type == "industry":
            matches = get_codes_for_industry(matched_value, self.inverted_index)
            directory_codes = [f"{m['code']} - {m['description']}" for m in matches]

        # Use fallback if direct classification yielded zero codes
        if not directory_codes:
            subindustries = self._collect_subindustries_from_match(item_type, matched_value)
            parent_industry = matched_value if item_type == "industry" else None
            directory_codes = self._resolve_directory_codes_for_subindustries(subindustries, parent_industry) if subindustries else []

        if not directory_codes:
            return (value, fmt)

        logger.info(
            "Directory sector/industry mapping lookup | type=%s value='%s' matched='%s' | codes=%d | format=%s",
            item_type, value, matched_value, len(directory_codes), fmt,
        )
        for code in directory_codes:
            self._add_value(accumulator, "DirectoryCode", fmt, code)
        return None

    def _apply_directory_sector_industry_matches(
        self,
        items: List[Dict[str, str]],
        accumulator: Dict[str, Dict[str, Set[str]]],
    ) -> List[Tuple[str, str]]:
        """
        Map sector/industry items -> subindustries -> directory codes.
        Return only 'other' items as keyword pairs for the embedding flow.
        """
        sectors_from_map = _dedupe_preserve_case_insensitive(
            [row["sector"] for row in self.directory_subindustry_map]
        )
        industries_from_map = _dedupe_preserve_case_insensitive(
            [row["industry"] for row in self.directory_subindustry_map]
        )

        other_keywords: List[Tuple[str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            result = self._process_single_directory_item(
                item, accumulator, sectors_from_map, industries_from_map,
            )
            if result is not None:
                other_keywords.append(result)

        return self._dedupe_keyword_pairs(other_keywords)

    async def _identify_directory_keywords(self, user_input: str) -> List[Dict[str, str]]:
        """
        Identify directory intent as sector/industry/other with include/exclude format.
        Expected model output is a JSON array with items containing:
        - type: sector|industry|other
        - value: str
        - format: include|exclude
        """
        if not user_input or not self.directory_identifier_prompt_template:
            return []

        try:
            response = await self._make_llm_request(
                system_prompt=self.directory_identifier_prompt_template,
                user_prompt=user_input,
                model_name=self.config.MODEL_NAME
            )
            content = self._extract_llm_content(response)
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                parsed = [parsed]
            if not isinstance(parsed, list):
                return []

            output: List[Dict[str, str]] = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                item_type = str(item.get("type", "other")).strip().lower()
                if item_type not in {"sector", "industry", "other"}:
                    item_type = "other"
                value = str(item.get("value", "")).strip()
                if not value:
                    continue
                fmt = self._normalize_format(item.get("format"))
                output.append(
                    {
                        "type": item_type,
                        "value": value,
                        "format": fmt,
                    }
                )

            seen = set()
            deduped: List[Dict[str, str]] = []
            for item in output:
                key = (
                    item["type"],
                    item["value"].lower(),
                    item["format"],
                )
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(item)

            return deduped
        except Exception as exc:
            logger.warning("Failed to parse directory identifier response: %s", exc)
            return []

    def _dedupe_keyword_pairs(self, keywords: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        seen: Set[Tuple[str, str]] = set()
        deduped: List[Tuple[str, str]] = []
        for value, fmt in keywords:
            normalized_value = str(value).strip()
            if not normalized_value:
                continue
            normalized_fmt = self._normalize_format(fmt)
            key = (normalized_value.lower(), normalized_fmt)
            if key in seen:
                continue
            seen.add(key)
            deduped.append((normalized_value, normalized_fmt))
        return deduped

    def _create_accumulator(self) -> Dict[str, Dict[str, Set[str]]]:
        def blank() -> Dict[str, Any]:
            return {"include": set(), "exclude": set(), "reasoning": []}

        return {
            "HighLevelSicCode": blank(),
            "UKSIC07Code_2": blank(),
            "UKSIC07Code": blank()
        }

    def _normalize_format(self, value: Optional[str]) -> str:
        return "exclude" if isinstance(value, str) and value.strip().lower() == "exclude" else "include"

    def _extract_llm_content(self, response: dict) -> str:
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content")

        if isinstance(content, list):
            content = "\n".join(str(x) for x in content if x)

        if not isinstance(content, str):
            raise ValueError("LLM response missing content")

        cleaned = content.strip()
        if self.json_init in cleaned:
            cleaned = cleaned.split(self.json_init, 1)[1].split(self.json_end, 1)[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()

        return cleaned

    def _add_value(self, accumulator: Dict[str, Dict[str, Any]], bucket: str, fmt: str, value: Optional[str] = None, reasoning: Optional[str] = None) -> None:
        if bucket not in accumulator:
            return
        if value:
            normalized = value.strip()
            if not normalized:
                return
            key = "exclude" if fmt == "exclude" else "include"
            accumulator[bucket][key].add(normalized)
        if reasoning:
            accumulator[bucket]["reasoning"].append(reasoning)

    def _register_new_alias(self, matcher: Optional[FAISSMatcher], key: str, aliases: List[str]) -> None:
        if not matcher or not key or not aliases:
            return
        normalized_aliases = _dedupe_preserve_case_insensitive(aliases)
        if not normalized_aliases:
            return

        existing = []
        if hasattr(matcher, "alias_map"):
            existing = matcher.alias_map.get(key, [])
        merged = _dedupe_preserve_case_insensitive(existing + normalized_aliases)

        try:
            matcher.add_mapping(key, merged, persist=True)
        except Exception as exc:
            logger.warning(f"Failed to register new alias for '{key}': {exc}")

    def _sic_get_value(self, item: Dict[str, str]) -> str:
        """Extract and normalize the 'value' field from a SIC item."""
        return str(item.get("value", "")).strip()

    def _process_sic_sector_code_item(
        self,
        value: str,
        fmt: str,
        accumulator: Dict[str, Dict[str, Set[str]]],
        fallback_sic: List[Tuple[str, str]],
    ) -> None:
        code = value.split("-")[0].strip().upper()
        entries = self.sic_sector_index.get(code)

        if not entries:
            fallback_sic.append((value, fmt))
            return

        # HighLevelSicCode
        high_level_reasoning = None
        for entry in entries:
            sector_code = entry.get("SIC_Sector_Code", "").strip()
            sector_desc = entry.get("SIC_Sector_Description", "").strip()
            if sector_code and sector_desc:
                high_level_reasoning = f"the query matched to the SIC sector: '{sector_code} - {sector_desc}'"
                break

        # 5-digit mappings for all entries
        for entry in entries:
            four_code = entry.get("SIC_5Digit_Code", "").strip()
            four_desc = entry.get("SIC_5Digit_Description", "").strip()
            if four_code and four_desc:
                val = f"{four_code} - {four_desc}"
                self._add_value(
                    accumulator,
                    "UKSIC07Code",
                    fmt,
                    val,
                )
                
        if high_level_reasoning:
            self._add_value(
                accumulator,
                "UKSIC07Code",
                fmt,
                reasoning=high_level_reasoning,
            )
        

    def _process_sic_2digit_code_item(
        self,
        value: str,
        fmt: str,
        accumulator: Dict[str, Dict[str, Set[str]]],
        fallback_sic: List[Tuple[str, str]],
    ) -> None:
        code = value.split("-")[0].strip()
        entries = self.sic_2digit_index.get(code)

        if not entries:
            fallback_sic.append((value, fmt))
            return

        # This level’s own description
        # two_desc = entries[0].get("SIC_2Digit_Description", "").strip()
        # if two_desc:
        #     val = f"{code} - {two_desc}"
        #     self._add_value(
        #         accumulator,
        #         "UKSIC07Code_2",
        #         fmt,
        #         val,
        #         reasoning=f"the query matched to the SIC 2-digit code: '{val}'"
        #     )

        two_digit_level_reasoning = None
        for entry in entries:
            sector_code = entry.get("SIC_2Digit_Code", "").strip()
            sector_desc = entry.get("SIC_2Digit_Description", "").strip()
            if sector_code and sector_desc:
                two_digit_level_reasoning = f"the query matched to the SIC sector: '{sector_code} - {sector_desc}'"
                break

        # Sector + 4-digit codes
        for entry in entries:
            four_code = entry.get("SIC_5Digit_Code", "").strip()
            four_desc = entry.get("SIC_5Digit_Description", "").strip()
            if four_code and four_desc:
                val = f"{four_code} - {four_desc}"
                self._add_value(
                    accumulator,
                    "UKSIC07Code",
                    fmt,
                    val,
                )

        if two_digit_level_reasoning:
            self._add_value(
                accumulator,
                "UKSIC07Code",
                fmt,
                reasoning=two_digit_level_reasoning,
            )

    def _process_sic_hierarchy_prefix_item(
        self,
        value: str,
        fmt: str,
        accumulator: Dict[str, Dict[str, Set[str]]],
        fallback_sic: List[Tuple[str, str]],
        index: Dict[str, List[Dict[str, str]]],
        code_label: str,
    ) -> None:
        code = value.split("-")[0].strip()
        entries = index.get(code)

        if not entries:
            fallback_sic.append((value, fmt))
            return

        seen_codes: Set[str] = set()
        for entry in entries:
            five_code = str(entry.get("SIC_5Digit_Code", "")).strip()
            five_desc = str(entry.get("SIC_5Digit_Description", "")).strip()
            if not five_code or not five_desc or five_code in seen_codes:
                continue
            seen_codes.add(five_code)
            self._sic_apply_code_mapping(
                f"{five_code} - {five_desc}",
                fmt,
                accumulator,
            )

        if seen_codes:
            self._add_value(
                accumulator,
                "UKSIC07Code",
                fmt,
                reasoning=f"the query matched to the SIC {code_label} code: '{code}'",
            )

    def _process_SIC_5Digit_Code_item(
        self,
        value: str,
        fmt: str,
        accumulator: Dict[str, Dict[str, Set[str]]],
        fallback_sic: List[Tuple[str, str]],
    ) -> None:

        
        code = value.split("-")[0].strip()
        entry = self.sic_4digit_index.get(code)

        if not entry:
            if re.fullmatch(r"\d{5}", code):
                self._add_value(
                    accumulator,
                    "UKSIC07Code",
                    fmt,
                    reasoning=f"the SIC 5-digit code '{code}' does not exist in the SIC hierarchy mapping",
                )
                return
            fallback_sic.append((value, fmt))
            return

        # 5-digit description
        four_desc = entry.get("SIC_5Digit_Description", "").strip()
        desc = f"{code} - {four_desc}"
        self._sic_apply_code_mapping(desc, fmt, accumulator)

        # Sector info
        # Sector and 2-digit info removed to prevent L1/L2 expansion for L4 matches


    def _process_sic_items(
        self,
        items: List[Dict[str, str]],
        accumulator: Dict[str, Dict[str, Set[str]]]
    ) -> Dict[str, List[Tuple[str, str]]]:
        fallback_sic: List[Tuple[str, str]] = []
        directory_keywords: List[Tuple[str, str]] = []

        for item in items:
            value = self._sic_get_value(item)
            if not value:
                continue

            logger.debug("Processing SIC item: %s", item)

            fmt = self._normalize_format(item.get("format"))
            # directory_keywords.append((value, fmt))  <-- REMOVED

            item_type_upper = str(item.get("type", "")).upper()

            if item_type_upper == "SIC_SECTOR_CODE":
                self._process_sic_sector_code_item(value, fmt, accumulator, fallback_sic)
            elif item_type_upper == "SIC_2DIGIT_CODE":
                self._process_sic_2digit_code_item(value, fmt, accumulator, fallback_sic)
            elif item_type_upper == "SIC_3DIGIT_CODE":
                self._process_sic_hierarchy_prefix_item(
                    value,
                    fmt,
                    accumulator,
                    fallback_sic,
                    self.sic_3digit_hierarchy_index,
                    "3-digit",
                )
            elif item_type_upper == "SIC_4DIGIT_CODE":
                self._process_sic_hierarchy_prefix_item(
                    value,
                    fmt,
                    accumulator,
                    fallback_sic,
                    self.sic_4digit_hierarchy_index,
                    "4-digit",
                )
            elif item_type_upper == "SIC_5DIGIT_CODE":
                self._process_SIC_5Digit_Code_item(value, fmt, accumulator, fallback_sic)
            else:
                # Treat as generic keyword for directory/fallback
                directory_keywords.append((value, fmt))
                fallback_sic.append((value, fmt))


        return {"fallback_sic": fallback_sic}



    def _sic_apply_code_mapping(
        self,
        entry: str,
        fmt: str,
        accumulator: Dict[str, Dict[str, Any]]
    ) -> None:
        """Apply SIC code and its parent sector/2-digit mappings to the accumulator."""
        code = entry.split("-", 1)[0].strip()
        mapping_entry = self.sic_4digit_index.get(code)
        # 1. 5-Digit SIC (UKSIC07Code)
        self._add_value(
            accumulator, 
            "UKSIC07Code", 
            fmt, 
            entry, 
            reasoning=f"the query matched to the SIC code: '{entry}'"
        )
        
        # if mapping_entry:
        #     # 2. 2-Digit SIC (UKSIC07Code_2)
        #     two_code = mapping_entry.get("SIC_2Digit_Code")
        #     two_desc = mapping_entry.get("SIC_2Digit_Description")
        #     if two_code and two_desc:
        #         val = f"{two_code} - {two_desc}"
        #         self._add_value(
        #             accumulator, 
        #             "UKSIC07Code_2", 
        #             fmt, 
        #             val,
        #             reasoning=f"the query matched to the SIC 2-digit code: '{val}'"
        #         )
            
        #     # 3. High-Level Sector (HighLevelSicCode)
        #     sec_code = mapping_entry.get("SIC_Sector_Code")
        #     sec_desc = mapping_entry.get("SIC_Sector_Description")
        #     if sec_code and sec_desc:
        #         val = f"{sec_code} - {sec_desc}"
        #         self._add_value(
        #             accumulator, 
        #             "HighLevelSicCode", 
        #             fmt, 
        #             val,
        #             reasoning=f"the query matched to the SIC sector: '{val}'"
        #         )


    async def _augment_sic_with_fallback(
        self,
        accumulator: Dict[str, Dict[str, Set[str]]],
        keywords: List[Tuple[str, str]]
    ) -> None:

        # Process each keyword
        for keyword, fmt in keywords:
            query = keyword.strip()
            if not query:
                continue

            logger.info("SIC augmentation query='%s', format='%s'", query, fmt)

            sic_codes: List[str] = []
            description_matches = self._get_codes_by_sic_description(query)
            if description_matches:
                logger.info(
                    "SIC description fallback | query='%s' | codes=%d",
                    query,
                    len(description_matches),
                )
                sic_codes.extend(description_matches)
            else:

                # 1. Use the same LLM-based classification as directory codes
                #    to determine if query maps to a sector, industry, or other
                classified_items = await self._identify_directory_keywords(query)
            
                sectors_from_map = _dedupe_preserve_case_insensitive(
                    [row["sector"] for row in self.directory_subindustry_map]
                )
                industries_from_map = _dedupe_preserve_case_insensitive(
                    [row["industry"] for row in self.directory_subindustry_map]
                )

                for item in classified_items:
                    item_type = str(item.get("type", "other")).strip().lower()
                    item_value = str(item.get("value", "")).strip()
                    
                    if not item_value:
                        continue
                    if item_value.lower() in {"sic", "uksic", "uksic07", "sic code", "sic codes"}:
                        continue

                    if item_type == "sector":
                        matched_sector = self._resolve_option_from_list(item_value, sectors_from_map)
                        if matched_sector:
                            matches = get_codes_for_sector(matched_sector, self.sic_inverted_index)
                            sic_codes.extend([f"{m['code']} - {m['description']}" for m in matches])
                            logger.info("SIC sector match | value='%s' matched='%s' | codes=%d", item_value, matched_sector, len(matches))
                        
                    elif item_type == "industry":
                        matched_industry = self._resolve_option_from_list(item_value, industries_from_map)
                        if matched_industry:
                            matches = get_codes_for_industry(matched_industry, self.sic_inverted_index)
                            sic_codes.extend([f"{m['code']} - {m['description']}" for m in matches])
                            logger.info("SIC industry match | value='%s' matched='%s' | codes=%d", item_value, matched_industry, len(matches))

                    else:
                        # type == "other" -> subindustry-level resolution
                        best_alias = item_value
                        
                        # --- Fast Path: Exact Subindustry Match ---
                        subindustries = _dedupe_preserve_case_insensitive(
                            [row.get("sub_industry", "") for row in getattr(self, "directory_subindustry_map", [])]
                        )
                        exact_match = self._resolve_option_from_list(item_value, subindustries)

                        if exact_match:
                            logger.info("SIC short-circuit: Exact subindustry match found for '%s': %s", item_value, exact_match)
                            best_alias = exact_match
                        elif self._directory_has_valid_matcher():
                            canonical_matches = self._directory_safe_find_matches(item_value)
                            if canonical_matches:
                                 resolved_alias = await self._directory_resolve_best_alias(item_value, canonical_matches)
                                 if resolved_alias:
                                     best_alias = resolved_alias
                                     logger.info("SIC fallback mapped free-form query '%s' to canonical '%s'", item_value, best_alias)
                        else:
                            token_match = self._resolve_subindustry_by_tokens(item_value, subindustries)
                            if token_match:
                                best_alias = token_match
                                logger.info("SIC fallback token-mapped query '%s' to subindustry '%s'", item_value, best_alias)

                        matches = get_codes_for_subindustry(best_alias, self.sic_inverted_index, include_secondary=False)
                        if not matches:
                            matches = get_codes_for_subindustry(best_alias, self.sic_inverted_index, include_secondary=True)
                        
                        # If still no codes, try resolving the parent industry from the best_alias via the map
                        if not matches and best_alias:
                            parent_industry = next(
                                (row["industry"] for row in self.directory_subindustry_map if row.get("sub_industry", "").strip().lower() == best_alias.strip().lower()), 
                                None
                            )
                            if parent_industry:
                                 logger.info("SIC fallback ascending to parent industry '%s' for alias '%s'", parent_industry, best_alias)
                                 matches = get_codes_for_industry(parent_industry, self.sic_inverted_index)

                        if matches:
                            sic_codes.extend([f"{m['code']} - {m['description']}" for m in matches])
                    
            if not sic_codes:
                logger.info("SIC inverted index lookup | no codes found for query='%s'", query)
            else:
                logger.info("SIC inverted index lookup | query='%s' | codes=%d | format=%s", query, len(sic_codes), fmt)
                for code in sic_codes:
                    self._sic_apply_code_mapping(code, fmt, accumulator)



    def _directory_has_valid_matcher(self) -> bool:
        return bool(getattr(self, "directory_matcher", None)) and hasattr(self.directory_matcher, "alias_map")

    def _directory_add_simple_keywords(
        self,
        accumulator: Dict[str, Dict[str, Set[str]]],
        keywords: List[Tuple[str, str]],
    ) -> None:
        for keyword, fmt in keywords:
            self._add_value(accumulator, "DirectoryCode", fmt, keyword)

    def _directory_safe_find_matches(self, query: str) -> List[Tuple[str, float]]:
        try:
            return self.directory_matcher.find_best_match(
                query,
                top_k=5,
                threshold=0.35,
            )
        except Exception as exc:
            logger.warning(f"Directory embedding search failed for '{query}': {exc}")
            return []

    def _directory_build_canonical_matches(
        self,
        raw_matches: List[Tuple[str, float]],
    ) -> List[Tuple[str, float]]:
        canonical_matches: List[Tuple[str, float]] = []
        seen_canonicals: Set[str] = set()

        for name, score in raw_matches:
            canonical = None
            if hasattr(self.directory_matcher, "resolve_canonical_key"):
                canonical = self.directory_matcher.resolve_canonical_key(name)
            canonical = canonical or name

            key = canonical.strip().lower()
            if not key or key in seen_canonicals:
                continue

            seen_canonicals.add(key)
            canonical_matches.append((canonical, score))

            if len(canonical_matches) >= 5:
                break

        return canonical_matches

    async def _directory_resolve_best_alias(
        self,
        query: str,
        canonical_matches: List[Tuple[str, float]],
    ) -> Optional[str]:
        best_alias: Optional[str] = None

        if canonical_matches:
            validated_alias, _ = await self._validate_matches_with_llm(
                query,
                canonical_matches[:5],
            )
            if validated_alias:
                best_alias = validated_alias

        logger.info("Validated directory alias for '%s': %s", query, best_alias)
        return best_alias

    async def _directory_process_fallback_aliases(
        self,
        query: str,
        fmt: str,
        accumulator: Dict[str, Dict[str, Set[str]]],
    ) -> None:
        fallback_aliases = await self._fallback_map_directory(query)
        if not fallback_aliases:
            return

        self._register_new_alias(self.directory_matcher, query, fallback_aliases)

        for entry in fallback_aliases:
            normalized = entry.strip()
            if normalized:
                self._add_value(accumulator, "DirectoryCode", fmt, normalized)

    def _directory_resolve_alias_values(
        self,
        best_alias: str,
    ) -> Tuple[List[str], Optional[str]]:
        alias_values: List[str] = []
        canonical_key: Optional[str] = None

        if hasattr(self.directory_matcher, "resolve_canonical_key"):
            canonical_key = self.directory_matcher.resolve_canonical_key(best_alias)

        alias_map = self.directory_matcher.alias_map

        if canonical_key and canonical_key in alias_map:
            alias_values = alias_map.get(canonical_key, [])
        elif best_alias in alias_map:
            canonical_key = best_alias
            alias_values = alias_map.get(best_alias, [])

        logger.debug(
            "Resolved directory alias values for canonical key '%s': %s",
            canonical_key or best_alias,
            alias_values,
        )

        return alias_values, canonical_key

    def _directory_add_alias_values(
        self,
        alias_values: List[str],
        fmt: str,
        accumulator: Dict[str, Dict[str, Set[str]]],
        best_alias: str,
        canonical_key: Optional[str],
    ) -> None:
        logger.info(
            "Adding %d directory aliases for '%s' (canonical='%s')",
            len(alias_values),
            best_alias,
            canonical_key or best_alias,
        )

        for entry in alias_values:
            normalized = entry.strip()
            if normalized:
                self._add_value(accumulator, "DirectoryCode", fmt, normalized)

    async def _augment_directory_codes(
        self,
        accumulator: Dict[str, Dict[str, Set[str]]],
        keywords: List[Tuple[str, str]]
    ) -> None:
        if not self._directory_has_valid_matcher():
            self._directory_add_simple_keywords(accumulator, keywords)
            return

        for keyword, fmt in keywords:
            raw_query = keyword.strip()
            if not raw_query:
                continue

            query = self._normalize_directory_query(raw_query)
            if not query:
                query = raw_query

            logger.info(
                "Directory augmentation query='%s' normalized='%s', format='%s'",
                raw_query,
                query,
                fmt
            )

            best_alias = None
            
            # --- 1. Fast Path: Exact Subindustry Match ---
            # Avoid the LLM fallback and semantic embedding search if the query perfectly matches a canonical subindustry
            subindustries = _dedupe_preserve_case_insensitive(
                [row.get("sub_industry", "") for row in getattr(self, "directory_subindustry_map", [])]
            )
            exact_match = self._resolve_option_from_list(query, subindustries)
            
            if exact_match:
                logger.info("Directory short-circuit: Exact subindustry match found for '%s': %s", query, exact_match)
                best_alias = exact_match
            else:
                raw_matches = self._directory_safe_find_matches(query)
                logger.debug("Raw directory matches for '%s': %s", query, raw_matches)

                canonical_matches = self._directory_build_canonical_matches(raw_matches)
                logger.debug("Canonical directory matches for '%s': %s", query, canonical_matches)

                best_alias = await self._directory_resolve_best_alias(query, canonical_matches)

            if not best_alias:
                await self._directory_process_fallback_aliases(query, fmt, accumulator)
                continue

            alias_values, canonical_key = self._directory_resolve_alias_values(best_alias)

            if not alias_values:
                await self._directory_process_fallback_aliases(query, fmt, accumulator)
                continue

            self._directory_add_alias_values(alias_values, fmt, accumulator, best_alias, canonical_key)



    def _collect_from_matcher(self) -> Set[str]:
        options = set()
        if self.directory_matcher and hasattr(self.directory_matcher, "alias_map"):
            for values in self.directory_matcher.alias_map.values():
                for entry in values:
                    cleaned = self._dirfb_clean_entry(entry)
                    if cleaned:
                        options.add(cleaned)
        return options

    async def _collect_from_file(self) -> Set[str]:
        options = set()
        try:
            async with aiofiles.open(self.config.DIRECTORY_ALIAS_MAP_PATH, "r", encoding="utf-8") as f:
                content = await f.read()
                alias_data = json.loads(content)

            if isinstance(alias_data, dict):
                for values in alias_data.values():
                    for entry in values:
                        cleaned = self._dirfb_clean_entry(entry)
                        if cleaned:
                            options.add(cleaned)
        except Exception as exc:
            logger.warning(f"Failed to load directory alias options: {exc}")
        return options

    async def _dirfb_collect_options(self) -> Set[str]:
        """Return a cleaned set of possible directory alias values."""
        options_set = self._collect_from_matcher()

        if options_set:
            return options_set

        # From file if matcher had no entries
        return await self._collect_from_file()

    def _dirfb_clean_entry(self, entry: Any) -> Optional[str]:
        if isinstance(entry, str):
            cleaned = entry.strip()
            return cleaned if cleaned else None
        return None

    def _dirfb_parse_llm_content(self, response: dict) -> List[str]:
        content = (
            response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
            .replace(self.json_init, "")
            .replace(self.json_end, "")
        )

        if not content:
            return []

        try:
            suggestions = json.loads(content)
            if not isinstance(suggestions, list):
                return []
            return [
                str(item).strip()
                for item in suggestions
                if isinstance(item, str) and str(item).strip()
            ]
        except Exception:
            return []

    async def _dirfb_get_llm_suggestions(
        self,
        system_prompt: str,
        query: str,
        model_name: str
    ) -> List[str]:
        try:
            response = await self._make_llm_request(
                system_prompt=system_prompt,
                user_prompt=query,
                model_name=model_name,
            )
            return self._dirfb_parse_llm_content(response)

        except Exception as exc:
            logger.warning(f"Directory fallback mapping failed for '{query}': {exc}")
            return []

    async def _load_directory_codes(self) -> List[Dict[str, str]]:
        """Load full code list from JSON file."""
        codes_path = getattr(self.config, "DIRECTORY_ALL_CODES_PATH", "")
        if codes_path and os.path.exists(codes_path):
            try:
                async with aiofiles.open(codes_path, "r", encoding="utf-8") as f:
                    content = await f.read()
                    return json.loads(content)
            except Exception as e:
                logger.warning(f"Failed to load directory codes: {e}")
        return []

    def _filter_codes_by_substring(self, query: str, all_codes: List[Dict[str, str]]) -> List[str]:
        filtered = []
        if len(query.strip()) > 2:
            q = query.strip().lower()
            for item in all_codes:
                if q in item.get("description", "").lower():
                    filtered.append(f"{item['code']} - {item['description']}")
        return filtered

    def _normalize_directory_query(self, query: str) -> str:
        """
        Remove control words and generic nouns so directory matching focuses on
        the actual activity term while format (include/exclude) is handled separately.
        """
        if not query:
            return ""

        text = query.strip().lower()
        # Keep only alphanumerics and spaces for stable token processing.
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        tokens = [t for t in text.split() if t]

        stop_tokens = {
            "include", "including", "included",
            "exclude", "excluding", "excluded",
            "avoid", "without", "except", "remove", "not",
            "sector", "sectors", "industry", "industries", "subindustry", "subindustries",
            "company", "companies", "business", "businesses", "firm", "firms",
        }

        cleaned = [tok for tok in tokens if tok not in stop_tokens]
        return " ".join(cleaned).strip()

    def _normalize_match_token(self, token: str) -> str:
        t = token.strip().lower()
        if len(t) <= 3:
            return t
        if t.endswith("ies") and len(t) > 4:
            return t[:-3] + "y"
        if t.endswith("ing") and len(t) > 5:
            return t[:-3]
        if t.endswith("es") and len(t) > 4:
            return t[:-2]
        if t.endswith("s") and len(t) > 4:
            return t[:-1]
        if t.endswith("e") and len(t) > 4:
            return t[:-1]
        return t

    def _token_matches_description(self, query_token: str, description: str) -> bool:
        desc = description.lower()
        if query_token in desc:
            return True

        q_norm = self._normalize_match_token(query_token)
        if q_norm and q_norm in desc:
            return True

        desc_tokens = re.findall(r"[a-z0-9]+", desc)
        q_head = q_norm[:5] if len(q_norm) >= 5 else q_norm

        for desc_token in desc_tokens:
            if self._match_token_pair(q_norm, q_head, desc_token):
                return True

        return False

    def _match_token_pair(self, q_norm: str, q_head: str, desc_token: str) -> bool:
        d_norm = self._normalize_match_token(desc_token)
        if not d_norm:
            return False

        if q_norm and (q_norm in d_norm or d_norm in q_norm):
            return True

        d_head = d_norm[:5] if len(d_norm) >= 5 else d_norm
        if q_head and d_head and q_head == d_head:
            return True

        return False

    def _filter_codes_by_keywords(self, query_parts: set, all_codes: List[Dict[str, str]]) -> List[str]:
        filtered = []
        for item in all_codes:
            desc = item.get("description", "").lower()
            if any(self._token_matches_description(p, desc) for p in query_parts):
                    filtered.append(f"{item['code']} - {item['description']}")
        return filtered

    def _filter_directory_codes(self, query: str, all_codes: List[Dict[str, str]]) -> List[str]:
        """Filter codes based on query keywords."""
        normalized_query = self._normalize_directory_query(query) or query
        query_parts = {p.lower() for p in normalized_query.split() if len(p) > 2}
        
        if not query_parts:
             filtered = self._filter_codes_by_substring(normalized_query, all_codes)
        else:
            filtered = self._filter_codes_by_keywords(query_parts, all_codes)
        
        # Dedupe and sort
        filtered = sorted(set(filtered))
        if len(filtered) > 50:
            filtered = filtered[:50]
        return filtered

    def _get_directory_options_prompt(self, options: str) -> str:
        """Format prompt with filtered options."""
        try:
            return self.directory_fallback_template.format(directory_options=options)
        except Exception as e:
            logger.warning("Failed to format directory template: %s", e)
            return self.directory_fallback_template

    async def _fallback_map_directory(self, query: str) -> List[str]:
        self._log_fallback_stage(
            flow="directory",
            stage="start",
            query=query,
            semantic_ready=bool(self.directory_semantic_fallback),
        )

        if not self.directory_semantic_fallback:
            if not self.directory_fallback_template:
                self._log_fallback_stage(
                    flow="directory",
                    stage="legacy_unavailable",
                    query=query,
                    level="warning",
                    has_template=bool(self.directory_fallback_template),
                )
                return []

            all_codes = await self._load_directory_codes()
            filtered = self._filter_directory_codes(query, all_codes)
            if not filtered:
                self._log_fallback_stage(
                    flow="directory",
                    stage="legacy_no_options",
                    query=query,
                )
                return []

            options = "\n".join(filtered)
            system_prompt = self._get_directory_options_prompt(options)
            model_name = getattr(self.config, "FALLBACK_LLM_MODEL", None) or self.config.MODEL_NAME
            self._log_fallback_stage(
                flow="directory",
                stage="legacy_llm_start",
                query=query,
                option_count=len(filtered),
                model=model_name,
            )
            selected = await self._dirfb_get_llm_suggestions(system_prompt, query, model_name)
            self._log_fallback_stage(
                flow="directory",
                stage="legacy_llm_done",
                query=query,
                selected_count=len(selected),
            )
            return selected

        candidates = await self._semantic_find_candidates(
            self.directory_semantic_fallback,
            query,
            top_k=self.FALLBACK_TOP_K,
            threshold=self.SEMANTIC_THRESHOLD,
        )
        self._log_fallback_stage(
            flow="directory",
            stage="semantic_candidates",
            query=query,
            candidate_count=len(candidates),
            threshold=self.SEMANTIC_THRESHOLD,
            top_k=self.FALLBACK_TOP_K,
            preview=self._fallback_candidate_preview(candidates),
        )
        if not candidates:
            self._log_fallback_stage(
                flow="directory",
                stage="no_candidates",
                query=query,
            )
            return []

        candidate_values = [value for value, _ in candidates]
        if len(candidate_values) <= self.FALLBACK_DIRECT_RETURN_LIMIT:
            self._log_fallback_stage(
                flow="directory",
                stage="direct_return",
                query=query,
                selected_count=len(candidate_values),
                threshold_rule=f"<= {self.FALLBACK_DIRECT_RETURN_LIMIT}",
            )
            return candidate_values

        selected = await self._llm_refine_candidates(
            query=query,
            candidate_values=candidate_values,
            taxonomy_label="directory code",
            model_name=self.config.FALLBACK_LLM_MODEL,
        )
        if selected:
            self._log_fallback_stage(
                flow="directory",
                stage="llm_refined_return",
                query=query,
                selected_count=len(selected),
            )
            return selected

        fallback_selected = self._fallback_from_high_confidence_candidates(candidates)
        self._log_fallback_stage(
            flow="directory",
            stage="high_confidence_return",
            query=query,
            selected_count=len(fallback_selected),
        )
        return fallback_selected

    def _finalize_accumulator(self, accumulator: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        final_result: Dict[str, Dict[str, Any]] = {}
        for key, groups in accumulator.items():
            final_result[key] = {
                "include": sorted(groups["include"]),
                "exclude": sorted(groups["exclude"]),
                "reasoning": groups.get("reasoning", [])
            }
        return final_result
    
    def _build_system_prompt(self, sectors: List[str], industries: List[str]) -> str:
        """Build the system prompt for the LLM."""
        try:
            # Get the directory of the current file
            template_path = PROMPTS_DIR / 'sector_industry_identifier.jinja2'
            
            # Read the template file
            with open(template_path, "r", encoding="utf-8") as f:
                template_content = f.read()
            import json
            # Format the template with the provided sectors and industries
            return template_content.format(
                sectors=json.dumps(sectors, ensure_ascii=False),
                industries=json.dumps(industries, ensure_ascii=False)
            )
        except Exception as e:
            logger.error(f"Error loading prompt template: {str(e)}")
            # Fallback to the default prompt if template loading fails
            return f"""You are a classification assistant that converts natural language into structured filters. You must only identify the sectors, industries and sub-industries from the user input prompt. Nothing else.

    Rules:
    1. Output ONLY a valid JSON array of objects with keys: type, value, format.
    2. Types: 'sector', 'industry', or 'other'.
    3. Values should only be sector, industry or subindustry related, avoid adding additional words to the final response.
    4. Format: 'include' or 'exclude'.
    5. Match sectors/industries exactly from the provided lists (case-insensitive).
    6. For negation, use 'exclude' format.
    7. If no match, use type 'other'.
    8. Only if the user input is exactly matching or very similar to the sector or industry then return type sector or industry accordingly. else return type as other only


    Sectors: {json.dumps(sectors, ensure_ascii=False)}
    Industries: {json.dumps(industries, ensure_ascii=False)}

    
Here are some Examples, the input is the user provided input, the output is the expected response from you, explanation is only for your understanding as to why that response was given

Example 1 
input: "FinTech and retail but not healthcare; also add plumbing"
output: [
  {{"type":"sector","value":"retail","format":"include"}},
  {{"type":"industry","value":"Fintech","format":"include"}},
  {{"type":"other","value":"plumbing","format":"include"}},
  {{"type":"sector","value":"healthcare","format":"exclude"}}
]
explanation : Fintech retail and healthcare are direct match to the sector list, plumbing does not match to any sector or industry so it would go into others

Example 2 
input: "taxi companies in UK"
output: [
  {{"type":"other","value":"taxi","format":"include"}}
]
explanation : taxi does not match to any sector or industry and taxi is more of a subindustry so it would go into others.

Example 3 
input: "Hospitals in Nowich"
output: [
  {{"type":"industry","value":"Health Care Providers & Services","format":"include"}}
]
explanation : Although there is no direct or similar match to hospitals to sector or industry, hospitals is a broad concept, so it would need to match to the best industry which was health care providers and services. 
"""        

    async def _make_llm_request(self, system_prompt: str, user_prompt: str, model_name: str = None) -> dict:
        """Make the actual API call to the LLM using AsyncOpenAI with Langfuse tracing."""
        
        if model_name is None:
            model_name = self.config.MODEL_NAME

        if not self.client:
            raw_url = self.config.API_BASE_URL
            base_url = raw_url
            if raw_url:
                if "api.openai.com" in raw_url:
                    if raw_url.endswith("/chat/completions"):
                        base_url = raw_url.replace("/chat/completions", "/")
                    elif raw_url.endswith("/responses"):
                        base_url = raw_url.replace("/responses", "/")
                    else:
                        base_url = raw_url
                else:
                    if raw_url.endswith("/chat/completions"):
                        base_url = raw_url.replace("/chat/completions", "/")
                    elif raw_url.endswith("/chat"):
                        base_url = raw_url.replace("/chat", "/")
                    else:
                        base_url = raw_url

            if base_url:
                self.client = AsyncOpenAI(
                    api_key=self.config.API_KEY,
                    base_url=base_url
                )
            else:
                self.client = AsyncOpenAI(
                    api_key=self.config.API_KEY
                )
        
        try:
            response = await self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,
                max_tokens=self.config.MAX_TOKENS,
                extra_headers={
                    "langfuse-observation-name": "sic_code_classifier"
                }
            )
            
            # Keep compatibility with existing code:
            return {
                "choices": [
                    {
                        "message": {
                            "content": response.choices[0].message.content
                        }
                    }
                ]
            }

        except Exception as e:
            # If there's an error and we haven't already tried the fallback model
            logger.warning(f"LLM request error: {e}")
            fallback_model = getattr(self.config, 'FALLBACK_LLM_MODEL', None)
            if model_name != fallback_model and fallback_model:
                logger.warning(f"Request failed with {model_name}, trying fallback model: {fallback_model}")
                return await self._make_llm_request(system_prompt, user_prompt, model_name=fallback_model)
            raise RuntimeError(f"LLM API request failed: {str(e)}")
    
    def _parse_llm_response(self, response: dict) -> List[Dict[str, str]]:
        """Parse and validate the LLM response."""
        try:
            content = response['choices'][0]['message']['content']
            # Handle potential code block formatting
            if self.json_init in content:
                content = content.split(self.json_init)[1].split(self.json_end)[0].strip()
            elif self.json_end in content:
                content = content.split(self.json_end)[1].split(self.json_end)[0].strip()
                
            # Parse the JSON response
            result = json.loads(content)
            
            # Validate the response structure
            if not isinstance(result, list):
                raise ValueError("Expected a JSON array in the response")
                
            # Validate each item in the response
            validated_items = []
            for item in result:
                try:
                    # This will raise a ValidationError if the item is invalid
                    validated = FilterItem(**item)
                    validated_items.append(validated.dict())
                except Exception as e:
                    logger.warning(f"Invalid filter item skipped: {item} - {str(e)}")
            return validated_items
            
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            raise ValueError(f"Failed to parse LLM response: {str(e)}")


    async def _validate_matches_with_llm(self, query: str, matches: List[Tuple[str, float]], top_n: int = 3) -> Tuple[Optional[str], float]:
        """
        Use LLM to validate and select the best match from embedding results.
        
        Args:
            query: The original search query
            matches: List of (match, score) tuples from embedding search
            top_n: Number of top matches to consider
            
        Returns:
            Tuple of (best_match, score) or (None, 0.0) if no good match
        """
        if not matches:
            logger.debug("LLM validation skipped for '%s' (no matches)", query)
            return None, 0.0
            
        # Take top N matches
        top_matches = matches[:top_n]
        match_texts = [m[0] for m in top_matches]
        logger.debug("LLM validation candidates for '%s': %s", query, top_matches)
        
        # Create a prompt for the LLM
        prompt_template = """You are an expert at matching search queries to business categories.
        Given the search query: "{query}"
        And these potential matches: {matches}
        
        Analyze if any of these matches are relevant to the query.
        - Matches are relevant if they represent the same trade, service, or industry.
        - Singular/plural forms are valid matches (e.g., 'plumber' matches 'plumbing companies').
        - If multiple matches are relevant, choose the most specific one.
        
        If you find a relevant match, respond with ONLY the exact text of the best match.
        If NONE of these matches are relevant, respond with exactly: "NO_MATCH"
        
        Your response: """
        
        prompt = prompt_template.format(
            query=query,
            matches="| ".join(match_texts)
        )
        
        try:
            response = await self._make_llm_request(
                system_prompt="You are a helpful assistant that matches search queries to business categories. Respond with only the exact text of the best match or 'NO_MATCH' if none are relevant.",
                user_prompt=prompt
            )
            
            selected_match = response['choices'][0]['message']['content'].strip()
            logger.debug("LLM validation raw selection for '%s': %s", query, selected_match)
            
            if selected_match.upper() == "NO_MATCH":
                logger.info("LLM validation returned NO_MATCH for '%s'", query)
                return None, 0.0
                
            # Find the selected match in our results
            for match, score in top_matches:
                if match.lower() == selected_match.lower():
                    logger.info("LLM validation chose '%s' for query '%s'", match, query)
                    return match, score
                    
            # If no exact match found, return None to trigger fallback
            logger.warning(
                "LLM validation selected '%s' which was not in candidates for '%s'",
                selected_match,
                query
            )
            return None, 0.0
                
        except Exception as e:
            logger.warning(f"Error in LLM validation: {str(e)}")
            return None, 0.0

    async def _get_llm_classification(self, query: str) -> List[str]:
        """
        Use LLM to classify a query into subindustries when no good matches are found.
        
        Args:
            query: The search query to classify
            
        Returns:
            List of matched subindustries
        """
        try:
            self._log_fallback_stage(
                flow="other",
                stage="start",
                query=query,
                semantic_ready=bool(self.directory_semantic_fallback),
            )

            if not self.directory_semantic_fallback:
                prompt_path = PROMPTS_DIR / "classify_subindustry.jinja2"
                async with aiofiles.open(prompt_path, "r", encoding="utf-8") as f:
                    template = await f.read()

                prompt = template.replace("$query", query)
                self._log_fallback_stage(
                    flow="other",
                    stage="legacy_llm_start",
                    query=query,
                    model=self.config.FALLBACK_LLM_MODEL,
                )
                response = await self._make_llm_request(
                    system_prompt="You are an expert at classifying business queries into subindustries.",
                    user_prompt=prompt,
                    model_name=self.config.FALLBACK_LLM_MODEL
                )
                response_text = (
                    response.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                parsed = self._extract_candidate_strings(response_text)
                self._log_fallback_stage(
                    flow="other",
                    stage="legacy_llm_done",
                    query=query,
                    selected_count=len(parsed),
                )
                return parsed

            candidates = await self._semantic_find_candidates(
                self.directory_semantic_fallback,
                query,
                top_k=self.FALLBACK_TOP_K,
                threshold=self.SEMANTIC_THRESHOLD,
            )
            self._log_fallback_stage(
                flow="other",
                stage="semantic_candidates",
                query=query,
                candidate_count=len(candidates),
                threshold=self.SEMANTIC_THRESHOLD,
                top_k=self.FALLBACK_TOP_K,
                preview=self._fallback_candidate_preview(candidates),
            )
            if not candidates:
                self._log_fallback_stage(
                    flow="other",
                    stage="no_candidates",
                    query=query,
                )
                return []

            candidate_values = [value for value, _ in candidates]
            if len(candidate_values) <= self.FALLBACK_DIRECT_RETURN_LIMIT:
                self._log_fallback_stage(
                    flow="other",
                    stage="direct_return",
                    query=query,
                    selected_count=len(candidate_values),
                    threshold_rule=f"<= {self.FALLBACK_DIRECT_RETURN_LIMIT}",
                )
                return candidate_values

            selected = await self._llm_refine_candidates(
                query=query,
                candidate_values=candidate_values,
                taxonomy_label="subindustry",
                model_name=self.config.FALLBACK_LLM_MODEL
            )
            if selected:
                self._log_fallback_stage(
                    flow="other",
                    stage="llm_refined_return",
                    query=query,
                    selected_count=len(selected),
                )
                return selected

            fallback_selected = self._fallback_from_high_confidence_candidates(candidates)
            self._log_fallback_stage(
                flow="other",
                stage="high_confidence_return",
                query=query,
                selected_count=len(fallback_selected),
            )
            return fallback_selected
            
        except Exception as e:
            self._log_fallback_stage(
                flow="other",
                stage="error",
                query=query,
                level="error",
                error=str(e),
            )
            return []  # Fallback to original query

    def _load_json_file(self, file_path: str) -> Any:
        """Load and parse a JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load JSON file {file_path}: {str(e)}")
            raise

    def _get_related_industries(self, sector_name: str, subindustry_map: List[Dict[str, str]]) -> List[str]:
        """Get all industries related to a sector from the subindustry map."""
        return list({
            item["industry"] for item in subindustry_map 
            if item["sector"].lower() == sector_name.lower()
        })

    def _get_related_subindustries(self, sector: str, industry: str, subindustry_map: List[Dict]) -> List[str]:
        """Get all subindustries for a specific sector and industry from subindustry_map."""
        return list({
            item["subindustry"] for item in subindustry_map 
            if item["sector"].lower() == sector.lower() 
            and item["industry"].lower() == industry.lower()
        })
  
    def _init_other_result(self, item: Dict[str, str]) -> Dict[str, Any]:
        return {
            "type": "other",
            "value": item["value"],
            "format": item["format"],
            "matched_aliases": [],
            "llm_generated": False,
        }

    async def _find_matcher_match(self, item_value: str) -> Optional[str]:
        """Find best match using embedding matcher and LLM validation."""
        matches = self.faiss_matcher.find_best_match(
            item_value,
            top_k=5,
            threshold=0.4,
        )

        if not matches:
            return None

        best_match, _ = await self._validate_matches_with_llm(
            item_value,
            matches,
            top_n=min(3, len(matches)),
        )
        return best_match

    async def _handle_llm_fallback(self, item_value: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Handle fallback to LLM classification when matcher fails."""
        subindustries = await self._get_llm_classification(item_value)
        if subindustries:
            result["matched_aliases"] = subindustries
            result["llm_generated"] = True

            try:
                self.faiss_matcher.add_mapping(item_value, subindustries)
            except Exception as e:
                logger.warning(
                    "Failed to update matcher with new mapping: %s",
                    str(e),
                )
        return result

    async def _process_other_with_matcher(
        self,
        item: Dict[str, str],
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        # Try to find matches using the embedding matcher
        best_match = await self._find_matcher_match(item["value"])

        if best_match:
            aliases = list(self.faiss_matcher.get_aliases_for_match(best_match) or [])
            result["matched_aliases"] = self._clean_other_aliases(aliases, best_match)
            return result

        # If we get here, no good matches were found - use LLM fallback
        return await self._handle_llm_fallback(item["value"], result)


    def _clean_other_aliases(
        self,
        aliases: List[Any],
        best_match: str,
    ) -> List[str]:
        clean_aliases = [
            alias.strip()
            for alias in aliases
            if isinstance(alias, str) and alias.strip()
        ]
        if not clean_aliases:
            clean_aliases = [best_match]
        return clean_aliases

    async def _process_other_llm_only(
        self,
        item: Dict[str, str],
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        subindustries = await self._get_llm_classification(item["value"])
        result["matched_aliases"] = subindustries
        result["llm_generated"] = True
        return result

    async def _process_other_item(self, item: Dict[str, str]) -> Dict[str, Any]:
        """Process an 'other' type item using embedding matching and LLM validation."""
        result = self._init_other_result(item)

        if self.faiss_matcher:
            try:
                return await self._process_other_with_matcher(item, result)
            except Exception as e:
                error_msg = f"Error in processing: {str(e)}"
                logger.error(error_msg, exc_info=True)

        # Fallback to LLM if the matcher is not available or there was an error
        return await self._process_other_llm_only(item, result)

    def _pllmr_load_sub_map(self, config_dir: str):
        base = config_dir or os.path.dirname(self.config.SIC_CODE_MAP_PATH)
        path = os.path.join(base, "subindustry_map.json")
        sic_2digit_path = os.path.join(base, "sic_code_2Digit_code.json")
        
        sub_map = self._load_json_file(path)
        
        # Load 2-digit map if available
        self.sic_2digit_map = {}
        try:
            sic_2digit_data = self._load_json_file(sic_2digit_path)
            if isinstance(sic_2digit_data, list):
                for item in sic_2digit_data:
                    code = item.get("SIC_2Digit_Code")
                    desc = item.get("SIC_2Digit_Description")
                    if code and desc:
                        self.sic_2digit_map[code] = f"{code} - {desc}"
        except Exception:
            logger.warning("Failed to load sic_code_2Digit_code.json")
            
        return sub_map


    def _pllmr_extract_valid_sets(self, sub_map):
        valid_secs = list({item["sector"] for item in sub_map})
        valid_inds = list({item["industry"] for item in sub_map})
        return valid_secs, valid_inds

    def _pllmr_init_state(self):
        return {
            "sectors_inc": set(),
            "sectors_exc": set(),
            "industries_inc": set(),
            "industries_exc": set(),
            "sub_inc": set(),
            "sub_exc": set(),
            "sic_2digit_inc": set(),
            "sic_2digit_exc": set(),
        }


    def _pllmr_first_pass(
        self,
        llm_response,
        state,
        sub_map,
        valid_secs,
        valid_inds
    ):
        other_items = []

        for item in llm_response:
            typ = item["type"].lower()
            val = item["value"]
            is_inc = item["format"].lower() == "include"

            if typ == "sector":
                self._pllmr_handle_sector(val, is_inc, sub_map, valid_secs, state, other_items)

            elif typ == "industry":
                self._pllmr_handle_industry(val, is_inc, sub_map, valid_inds, state, other_items)

            elif typ == "subindustry":
                self._pllmr_handle_subindustry(val, is_inc, sub_map, state, other_items)

            elif typ == "sic_2digit_code":
                self._pllmr_handle_sic_2digit(val, is_inc, state, other_items)

            elif typ == "other":
                other_items.append(item)

            else:
                other_items.append(item)


        return other_items

    def _pllmr_handle_sector(self, val, is_inc, sub_map, valid_secs, state, other_items):
        match = self._pllmr_match_case_insensitive(val, valid_secs)
        if not match:
            other_items.append({"type": "other", "value": val, "format": "include"})
            return

        if is_inc:
            state["sectors_exc"].discard(match)
            state["sectors_inc"].add(match)

            inds = self._get_related_industries(match, sub_map)
            state["industries_exc"].difference_update(inds)
            state["industries_inc"].update(inds)

            for ind in inds:
                subs = self._get_related_subindustries(match, ind, sub_map)
                state["sub_exc"].difference_update(subs)
                state["sub_inc"].update(subs)
        else:
            state["sectors_inc"].discard(match)
            state["sectors_exc"].add(match)

            inds = self._get_related_industries(match, sub_map)
            state["industries_inc"].difference_update(inds)
            state["industries_exc"].update(inds)

            for ind in inds:
                subs = self._get_related_subindustries(match, ind, sub_map)
                state["sub_inc"].difference_update(subs)
                state["sub_exc"].update(subs)

    def _pllmr_handle_industry(self, val, is_inc, sub_map, valid_inds, state, other_items):
        match = self._pllmr_match_case_insensitive(val, valid_inds)
        if not match:
            other_items.append({"type": "other", "value": val, "format": "include"})
            return

        if is_inc:
            state["industries_exc"].discard(match)
            state["industries_inc"].add(match)

            sectors = {item["sector"] for item in sub_map if item["industry"].lower() == val.lower()}
            for sec in sectors:
                subs = self._get_related_subindustries(sec, match, sub_map)
                state["sub_exc"].difference_update(subs)
                state["sub_inc"].update(subs)
        else:
            state["industries_inc"].discard(match)
            state["industries_exc"].add(match)

            sectors = {item["sector"] for item in sub_map if item["industry"].lower() == val.lower()}
            for sec in sectors:
                subs = self._get_related_subindustries(sec, match, sub_map)
                state["sub_inc"].difference_update(subs)
                state["sub_exc"].update(subs)

    def _pllmr_handle_subindustry(self, val, is_inc, sub_map, state, other_items):
        valid = {item["subindustry"] for item in sub_map}
        match = self._pllmr_match_case_insensitive(val, valid)
        if not match:
            other_items.append({"type": "other", "value": val, "format": "include"})
            return

        if is_inc:
            state["sub_exc"].discard(match)
            state["sub_inc"].add(match)
        else:
            state["sub_inc"].discard(match)
            state["sub_exc"].add(match)

    def _pllmr_handle_sic_2digit(self, val, is_inc, state, other_items):
        # Value might be "86" or "86 - Human health activities"
        # We need to match it against loaded map
        code_only = val.split(" - ")[0].strip()
        
        # Check direct mapping
        if hasattr(self, "sic_2digit_map") and code_only in self.sic_2digit_map:
            full_val = self.sic_2digit_map[code_only]
            if is_inc:
                 state["sic_2digit_exc"].discard(full_val)
                 state["sic_2digit_inc"].add(full_val)
            else:
                 state["sic_2digit_inc"].discard(full_val)
                 state["sic_2digit_exc"].add(full_val)
        else:
            # If not found in map, maybe treat as other or just add as is?
            # treating as other might trigger augmentation which failed before.
            # If it's a code like "86", assume it's valid if we can't find it? 
            # Or better, if map exists but code not found, it's invalid code.
            # But let's fallback to "other" if not found, to be safe.
            other_items.append({"type": "other", "value": val, "format": "include" if is_inc else "exclude"})


    def _pllmr_match_case_insensitive(self, value: str, options) -> Optional[str]:
        val_low = value.lower()
        return next((o for o in options if o.lower() == val_low), None)

    async def _pllmr_process_other_items(self, other_items):
        if not other_items:
            return []

        tasks = [self._process_other_item(it) for it in other_items]
        processed = await asyncio.gather(*tasks, return_exceptions=True)

        cleaned = []
        for p in processed:
            if isinstance(p, Exception):
                logger.error(f"Error processing other item: {str(p)}")
                continue
            cleaned.append(p)
        return cleaned

    def _update_state_from_aliases(self, state, aliases: List[str], fmt: str) -> None:
        """Update state using matched aliases."""
        if fmt == "exclude":
            state["sub_exc"].update(aliases)
            state["sub_inc"].difference_update(aliases)
        else:
            state["sub_inc"].update(aliases)
            state["sub_exc"].difference_update(aliases)

    def _update_state_from_value(self, state, value: str, fmt: str) -> None:
        """Update state using fallback value."""
        if fmt == "exclude":
            state["sub_inc"].discard(value)
            state["sub_exc"].add(value)
        else:
            state["sub_exc"].discard(value)
            state["sub_inc"].add(value)

    def _merge_single_other_item(self, item: Dict[str, Any], state) -> None:
        """Process a single item and update state."""
        aliases = item.get("matched_aliases")
        value = item.get("value")
        fmt = item.get("format", "include").lower()

        if aliases:
            self._update_state_from_aliases(state, aliases, fmt)
        else:
            self._update_state_from_value(state, value, fmt)

    def _pllmr_merge_other_items(self, processed, state):
        for item in processed:
            self._merge_single_other_item(item, state)

    def _pllmr_build_result(self, state):
        # Exclusions override inclusions
        state["sub_inc"].difference_update(state["sub_exc"])
        state["industries_inc"].difference_update(state["industries_exc"])
        state["sectors_inc"].difference_update(state["sectors_exc"])

        return {
            "sectors": {
                "include": list(state["sectors_inc"]),
                "exclude": list(state["sectors_exc"]),
            },
            "industries": {
                "include": list(state["industries_inc"]),
                "exclude": list(state["industries_exc"]),
            },
            "subindustries": {
                "include": list(state["sub_inc"]),
                "exclude": list(state["sub_exc"]),
            },
        }

    async def process_llm_response(
        self,
        llm_response: List[Dict[str, str]],
        config_dir: str = None
    ) -> List[Dict[str, Dict[str, List[str]]]]:

        try:
            sub_map = self._pllmr_load_sub_map(config_dir)
            valid_secs, valid_inds = self._pllmr_extract_valid_sets(sub_map)

            # inclusion/exclusion trackers
            state = self._pllmr_init_state()

            # -------- Pass 1: Categorize items --------
            other_items = self._pllmr_first_pass(llm_response, state, sub_map, valid_secs, valid_inds)

            # -------- Pass 2: Process "other" items --------
            processed_other = await self._pllmr_process_other_items(other_items)

            # -------- Pass 3: Merge “other” items into final state --------
            self._pllmr_merge_other_items(processed_other, state)

            # -------- Finalize output --------
            result = self._pllmr_build_result(state)

            return [result]

        except Exception as e:
            logger.error(f"Error in process_llm_response: {str(e)}")
            raise

# Main function that can be used as an entry point
async def process_input(
    user_input: str,
    config: Optional[Config] = None
) -> List[Dict[str, Dict[str, List[str]]]]:
    """
    Process user input and return structured filters with inclusion/exclusion lists.
    
    Args:
        user_input: The user's input text to process
        config: Optional configuration object
        
    Returns:
        List of dictionaries with 'column_name', 'inclusion', and 'exclusion' keys
        Example:
        [
            {
                "column_name": "sector",
                "inclusion": ["Manufacturing & Industrials"],
                "exclusion": ["Healthcare"]
            },
            {
                "column_name": "industry",
                "inclusion": ["Fintech", "Construction & Engineering"],
                "exclusion": []
            },
            {
                "column_name": "sub_industry",
                "inclusion": ["(HVAC) Heating Contractors & Consultants", ...],
                "exclusion": [...]
            },
            {
                "column_name": "other",
                "inclusion": ["plumbing", ...],
                "exclusion": [...]
            }
        ]
    """
    client = LLMClient(config)
    result = await client.classify_prompt(user_input)
    return result
