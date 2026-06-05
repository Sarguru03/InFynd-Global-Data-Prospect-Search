"""
AI Subsector Classifier
=======================
A streamlined service that processes JSON input and returns structured filters
for sectors and industries using an LLM, with strict deterministic lookup.
"""

import os
import copy
import json
import logging
from typing import Any, Dict, List, Optional, Tuple
from langfuse.openai import AsyncOpenAI
from pydantic import BaseModel, Field, validator
from pathlib import Path
from dotenv import load_dotenv
from jinja2 import Template
import aiofiles
import traceback
from src.utils.sentence_transformer_cache import get_sentence_transformer

logger = logging.getLogger("ai_subsector")
logger.setLevel(logging.INFO)
logger.propagate = False

MODULE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = MODULE_DIR / "config"
PROMPTS_DIR = MODULE_DIR / "prompts"
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
ENV_PATH = Path(__file__).resolve().parents[3] / ".env"
GENERIC_QUERY_WORDS = {
    "companies", "services", "firms", "business", "providers",
    "company", "service", "firm", "provider"
}
EMPTY_CLASSIFICATION_RESULT = {
    "company_sector": {"include": [], "exclude": []},
    "company_industry": {"include": [], "exclude": []},
    "company_sub_industry": {"include": [], "exclude": []}
}
VALID_FILTER_TYPES = {"sector", "industry", "other"}
VALID_FILTER_FORMATS = {"include", "exclude"}


def empty_classification_result() -> Dict[str, Dict[str, List[str]]]:
    return copy.deepcopy(EMPTY_CLASSIFICATION_RESULT)


def append_unique(target: List[str], value: str) -> None:
    if value not in target:
        target.append(value)


def normalize_match_text(value: str) -> str:
    """Normalize category labels for comparing LLM echoes with retriever keys."""
    import re
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


if not logger.handlers:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_DIR / "subsector.log")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s"))
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

# Load environment variables from project-level .env file
load_dotenv(str(ENV_PATH), override=True)

# Set Langfuse env vars explicitly if not present, for safety
if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
    val = os.getenv("LANGFUSEPUBLICKEY")
    if val:
        os.environ["LANGFUSE_PUBLIC_KEY"] = val
if not os.environ.get("LANGFUSE_SECRET_KEY"):
    val = os.getenv("LANGFUSESECRETKEY")
    if val:
        os.environ["LANGFUSE_SECRET_KEY"] = val


# Configuration
class Config:
    def __init__(self):
        # Required environment variables
        raw_api_key = os.getenv("OPENAIAPIKEY")
        self.API_KEY = (raw_api_key or "").strip()
            
        # Paths for matching
        self.CONFIG_DIR = CONFIG_DIR
        self.ALIAS_MAP_PATH = self.CONFIG_DIR / "alias_map.json"
        self.EMBEDDING_BIN_PATH = self.CONFIG_DIR / "subsector_embeddings.bin"

        # Optional environment variables with defaults
        self.MODEL_NAME = os.getenv("LLMMODEL", "gpt-4.1-mini")
        self.FALLBACK_LLM_MODEL = os.getenv("FALLBACKLLMMODEL", "gpt-4.1")
        self.API_BASE_URL = os.getenv("LLMAPIURL", "https://api.openai.com/v1/chat/completions")
        self.TIMEOUT = int(os.getenv("REQUESTTIMEOUT", "60"))
        self.MAX_TOKENS = int(os.getenv("MAXTOKENS", "2000"))
        self.EMBEDDING_MODEL_NAME = os.getenv(
            "SUBSECTOR_EMBEDDING_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )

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

class FAISSMatcher:
    """Handles embedding-based semantic matching for subindustries."""
    
    def __init__(self, config: Config):
        self.config = config
        self.alias_map: Dict[str, List[str]] = {}
        self.alias_heading_lookup: Dict[str, str] = {}
        self.subindustry_map: List[Dict[str, str]] = []
        self.vector_store: Any = None
        self._embedding_model = None
        self._load_alias_map()
        self._load_subindustry_map()
        self._load_vector_store()
        self._warm_embedding_model()

    def _load_alias_map(self):
        """Load the alias map for normalization."""
        try:
            if self.config.ALIAS_MAP_PATH.exists():
                with open(self.config.ALIAS_MAP_PATH, "r", encoding="utf-8") as f:
                    self.alias_map = json.load(f)
                self.alias_heading_lookup = {
                    normalize_match_text(heading): heading
                    for heading in self.alias_map.keys()
                }
                logger.info(f"Loaded {len(self.alias_map)} categories from alias map")
        except Exception as e:
            logger.error(f"Error loading alias map: {e}")

    def _canonical_alias_heading(self, heading: str) -> str:
        """Return the alias-map key for a retriever heading when separators differ."""
        return self.alias_heading_lookup.get(normalize_match_text(heading), heading)

    def _load_subindustry_map(self):
        """Load the deterministic subindustry map."""
        try:
            map_path = self.config.CONFIG_DIR / "subindustry_map.json"
            if map_path.exists():
                with open(map_path, "r", encoding="utf-8") as f:
                    self.subindustry_map = json.load(f)
                logger.info(f"Loaded {len(self.subindustry_map)} entries from subindustry map")
            else:
                self.subindustry_map = []
                logger.warning(f"Subindustry map not found at {map_path}")
        except Exception as e:
            logger.error(f"Error loading subindustry map: {e}")
            self.subindustry_map = []

    def _load_vector_store(self):
        """Load the subsector embeddings."""
        try:
            if self.config.EMBEDDING_BIN_PATH.exists():
                from gensim.models import KeyedVectors
                logger.info(f"Loading embeddings from {self.config.EMBEDDING_BIN_PATH}")
                self.vector_store = KeyedVectors.load(str(self.config.EMBEDDING_BIN_PATH), mmap='r')
                self.vector_store.fill_norms()
                logger.info("Embeddings loaded successfully")
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")

    def _warm_embedding_model(self):
        """Load the query embedding model during service initialization."""
        if not self.vector_store:
            return
        try:
            self._embedding_model = get_sentence_transformer(self.config.EMBEDDING_MODEL_NAME)
            logger.info("Initialized subsector query embedding model: %s", self.config.EMBEDDING_MODEL_NAME)
        except Exception as e:
            self._embedding_model = None
            logger.warning("Failed to initialize subsector query embedding model: %s", e)

    def _get_embedding_model(self):
        if self._embedding_model is None:
            self._embedding_model = get_sentence_transformer(self.config.EMBEDDING_MODEL_NAME)
        return self._embedding_model

    def normalize_query(self, query: str) -> str:
        """Normalize query for better matching: lowercase, singularize, remove junk."""
        import re
        # 1. Lowercase and remove punctuation
        val = query.strip().lower()
        # Replace '&' with 'and' before removing punctuation to be consistent
        val = val.replace('&', ' and ')
        val = re.sub(r'[^\w\s]', ' ', val)
        
        # 2. Remove generic words
        words = val.split()
        words = [w for w in words if w not in GENERIC_QUERY_WORDS]
        
        # 3. Basic singularization (plumbers -> plumber)
        # For simplicity, we handle common 's', 'es', 'ies' suffixes
        singular_words = []
        for w in words:
            if w.endswith('ies') and len(w) > 3:
                singular_words.append(w[:-3] + 'y')
            elif w.endswith('es') and len(w) > 2:
                singular_words.append(w[:-2])
            elif w.endswith('s') and not w.endswith('ss') and len(w) > 1:
                singular_words.append(w[:-1])
            else:
                singular_words.append(w)
        
        return " ".join(singular_words).strip()

    def normalize_value(self, value: str) -> str:
        """Normalize input using the alias map for exact matching."""
        val_clean = self.normalize_query(value)
        # Check against canonical headings first
        for canonical in self.alias_map.keys():
            if val_clean == self.normalize_query(canonical):
                return canonical
        return value

    def find_heading_matches(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        """Find the top K most similar headings with scores."""
        print("----------------------------------------")
        print("[RETRIEVER] QUERY:")
        print(query)

        if not self.alias_map:
            return []
            
        normalized_query = self.normalize_query(query)
        if not normalized_query:
            return []

        matched_headings = []
        seen_headings = set()

        # 1. Direct Match Check (Alias Map Headings)
        for heading in self.alias_map.keys():
            if self.normalize_query(heading) == normalized_query:
                matched_headings.append((heading, 1.0))
                seen_headings.add(heading)
                print("[RETRIEVER] RESULTS (Direct Match):")
                print([(heading, 1.0)])
                # Intentionally not returning early here to allow embedding search for more results

        # 2. Embedding Search
        if self.vector_store:
            try:
                # Try direct text index match first exactly
                if normalized_query in self.vector_store.key_to_index:
                    results = self.vector_store.most_similar(normalized_query, topn=k)
                    for heading, score in results:
                        canonical_heading = self._canonical_alias_heading(heading)
                        if canonical_heading not in seen_headings:
                            matched_headings.append((canonical_heading, score))
                            seen_headings.add(canonical_heading)
                else:
                    # TRUE SEMANTIC SEARCH
                    try:
                        import numpy as np
                        
                        query_vector = self._get_embedding_model().encode([normalized_query], normalize_embeddings=True)[0]
                        query_vector = query_vector.astype(np.float32)
                        
                        print("[EMBEDDING] VECTOR SHAPE:")
                        print(len(query_vector))

                        results = self.vector_store.similar_by_vector(query_vector, topn=k)
                        for heading, score in results:
                            canonical_heading = self._canonical_alias_heading(heading)
                            if canonical_heading not in seen_headings:
                                matched_headings.append((canonical_heading, score))
                                seen_headings.add(canonical_heading)
                    except ImportError:
                        import difflib
                        keys = list(self.vector_store.key_to_index.keys())
                        close_matches = difflib.get_close_matches(normalized_query, keys, n=1, cutoff=0.6)
                        if close_matches:
                            results = self.vector_store.most_similar(close_matches[0], topn=k)
                            for heading, score in results:
                                canonical_heading = self._canonical_alias_heading(heading)
                                if canonical_heading not in seen_headings:
                                    matched_headings.append((canonical_heading, score))
                                    seen_headings.add(canonical_heading)
            except Exception as e:
                print("========================================")
                print("[ERROR] ❌ FAILURE")
                print(str(e))
                logger.error(f"Error finding matches for {query}: {e}")

        # Keep top k results after combining direct match and embedding results
        # We sort them by score descending. Since direct match has 1.0, it will be at the top.
        matched_headings.sort(key=lambda x: x[1], reverse=True)
        res = matched_headings[:k]
        
        print("[RETRIEVER] RESULTS:")
        print(res)
        return res

    def find_top_matches(self, query: str, k: int = 5) -> List[str]:
        """Legacy wrapper: returns all expanded subsectors from top matched headings."""
        heading_matches = self.find_heading_matches(query, k=k)
        final_subsectors = []
        seen = set()
        
        for heading, _ in heading_matches:
            sub_list = self.alias_map.get(heading, [])
            for sub in sub_list:
                if sub not in seen:
                    final_subsectors.append(sub)
                    seen.add(sub)
        return final_subsectors

def normalize_query(query: str) -> str:
    """Normalize user input before sending to the LLM.
    Standardizes exclusion phrases and connectors for reliable classification."""
    query = query.lower().strip()

    # normalize connectors
    query = query.replace("&", " and ")

    # normalize exclusion phrases
    query = query.replace("but exclude", "exclude")
    query = query.replace("but not", "exclude")
    query = query.replace("except", "exclude")
    query = query.replace("without", "exclude")

    return query

 
class LLMClient:
    """Handles communication with the LLM API."""
    
    def __init__(self, config: Optional[Config] = None):
        """Initialize the LLM client."""
        self.config = config or Config()
        self.client = None
        self.matcher = FAISSMatcher(self.config)
    
    async def classify_prompt(self, prompt: str, sectors: List[str], industries: List[str], config_dir: str = None) -> List[Dict[str, Dict[str, List[str]]]]:
        """
        Classify the input prompt into structured filters using LLM.
        """   
        try:
            # Preprocess user input to normalize exclusion phrases
            prompt = normalize_query(prompt)
            logger.info("[classify_prompt] start normalized_prompt=%r", prompt)
            
            if not self.client:
                raw_api_key = getattr(self.config, "API_KEY", None)
                if not raw_api_key:
                    load_dotenv(str(ENV_PATH), override=False)
                    raw_api_key = os.getenv("OPENAIAPIKEY")
                
                api_key = str(raw_api_key or "").strip()
                if not api_key:
                     raise ValueError(f"OPENAI_API_KEY is missing via config or env. Checked path: {ENV_PATH}")

                self.client = AsyncOpenAI(api_key=api_key)

            system_prompt = await self._build_system_prompt(sectors, industries)
            response = await self._make_llm_request(system_prompt, prompt)
            parsed_response = self._parse_llm_response(response)
            
            result = await self.process_llm_response(parsed_response, sectors, industries)
            return result
        except Exception as e:
            logger.error(f"Error in LLM classification: {str(e)}")
            traceback.print_exc()
            return [empty_classification_result()]
    
    async def _build_system_prompt(self, sectors: List[str], industries: List[str]) -> str:
        """Build the system prompt for the LLM."""
        try:
            template_path = PROMPTS_DIR / "sector_industry_identifier.jinja2"
            async with aiofiles.open(template_path, "r", encoding="utf-8") as f:
                template_content = await f.read()
            
            # Use Jinja2 Template for proper rendering
            template = Template(template_content)
            return template.render(
                sectors=json.dumps(sectors, ensure_ascii=False),
                industries=json.dumps(industries, ensure_ascii=False)
            )
        except Exception as e:
            logger.error(f"Error loading prompt template: {str(e)}")
            return f"Error loading template. Sectors: {json.dumps(sectors)}, Industries: {json.dumps(industries)}"

    async def _make_llm_request(self, system_prompt: str, user_prompt: str, model_name: str = None) -> Any:
        """Make the actual API call to the LLM using AsyncOpenAI."""
        if model_name is None:
            model_name = self.config.MODEL_NAME

        try:
            response = await self.client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0,
                max_tokens=self.config.MAX_TOKENS
            )
            return response
        except Exception as e:
            fallback_model = self.config.FALLBACK_LLM_MODEL
            if model_name != fallback_model and fallback_model:
                logger.warning(f"Request failed with {model_name}, trying fallback model: {e}")
                return await self._make_llm_request(system_prompt, user_prompt, model_name=fallback_model)
            raise Exception(f"LLM API request failed: {str(e)}")
    
    def _parse_llm_response(self, response: Any) -> List[Dict[str, str]]:
        """Parse and validate the LLM response."""
        content = ""
        try:
            content = response.choices[0].message.content
            if '```json' in content:
                content = content.split('```json')[1].split('```')[0].strip()
            elif '```' in content:
                content = content.split('```')[1].split('```')[0].strip()
                
            result = json.loads(content)
            if not isinstance(result, list):
                raise ValueError("Expected a JSON array in the response")
                
            validated_items = []
            for item in result:
                try:
                    validated = FilterItem(**item)
                    validated_items.append(validated.dict())
                except Exception as e:
                    logger.warning(f"Invalid filter item skipped: {item} - {str(e)}")
            return validated_items
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            raise ValueError(f"Failed to parse LLM response: {str(e)}")

    async def _validate_matches_with_llm(self, query: str, matches: List[Tuple[str, float]], top_n: int = 3) -> List[Tuple[str, float]]:
        """
        Use LLM to validate and select ALL relevant matches from embedding results.
        Returns a list of (heading, score) tuples for every match the LLM deems relevant.
        """
        if not matches:
            return []
            
        top_matches = matches[:top_n]
        match_texts = [m[0] for m in top_matches]
        
        prompt_template = """You are an expert at matching search queries to business categories.
        Given the search query: "{query}"
        And these potential matches: {matches}
        
        Analyze which of these matches are relevant to the query.
        - Matches are relevant if they represent the same trade, service, or industry.
        - Singular/plural forms are valid matches (e.g., 'plumber' matches 'plumbing companies').
        - Return ALL matches that are relevant, not just the single best one.
        
        If you find relevant matches, respond with the exact text of each relevant match, separated by commas.
        If NONE of these matches are relevant, respond with exactly: "NO_MATCH"
        
        Your response: """
        
        prompt = prompt_template.format(
            query=query,
            matches=", ".join(match_texts)
        )
        
        try:
            response = await self._make_llm_request(
                system_prompt="You are a helpful assistant that matches search queries to business categories. Respond with the exact text of all relevant matches separated by commas, or 'NO_MATCH' if none are relevant.",
                user_prompt=prompt
            )
            
            raw_response = response.choices[0].message.content.strip()
            
            if raw_response.upper() == "NO_MATCH":
                return []
            
            # Parse comma-separated matches from LLM response. The model may echo
            # labels with harmless separator changes, e.g. Doctors Physicians for
            # Doctors/Physicians or Doctors_Physicians.
            selected_texts = [t.strip().strip('"').strip("'") for t in raw_response.split(",")]
            
            validated_matches = []
            normalized_top_matches = {
                normalize_match_text(match): (match, score)
                for match, score in top_matches
            }
            for selected in selected_texts:
                selected_match = normalized_top_matches.get(normalize_match_text(selected))
                if selected_match and selected_match not in validated_matches:
                    validated_matches.append(selected_match)
            
            if not validated_matches and top_matches[0][1] >= 0.75:
                logger.info(
                    "Using high-confidence retriever fallback for query=%r match=%r score=%.4f",
                    query,
                    top_matches[0][0],
                    top_matches[0][1],
                )
                return [top_matches[0]]
            
            return validated_matches
                
        except Exception as e:
            logger.warning(f"Error in LLM validation: {str(e)}")
            return []

    async def process_llm_response(
        self, 
        items: List[Dict[str, str]], 
        allowed_sectors: List[str], 
        allowed_industries: List[str]
    ) -> List[Dict[str, Any]]:
        """Process LLM classifications and apply business rules."""
        result = empty_classification_result()
        
        # Convert allowed values to maps for O(1) matching while preserving original casing.
        sector_lookup = {s.lower(): s for s in allowed_sectors}
        industry_lookup = {i.lower(): i for i in allowed_industries}

        found_sector = False
        found_industry = False

        # Rule 1: Sector Lookup
        for item in items:
            val = item.get("value", "").strip()
            item_type = item.get("type", "other").lower()
            fmt = item.get("format", "include").lower()
            
            if not val:
                continue

            if item_type == "sector" or (val.lower() in sector_lookup):
                # We normalize the value to the one in our allowed list if possible
                matched_val = sector_lookup.get(val.lower(), val)
                if fmt in result["company_sector"]:
                    append_unique(result["company_sector"][fmt], matched_val)
                found_sector = True
                
                # Fetch subindustries & industries from map based on sector match
                for entry in self.matcher.subindustry_map:
                    if entry.get("sector", "").lower() == matched_val.lower():
                        if fmt in result["company_industry"]:
                            append_unique(result["company_industry"][fmt], entry["industry"])
                        if fmt in result["company_sub_industry"]:
                            append_unique(result["company_sub_industry"][fmt], entry["sub_industry"])

        # Rule 2: Industry Lookup (only if no sector found)
        if not found_sector:
            for item in items:
                val = item.get("value", "").strip()
                item_type = item.get("type", "other").lower()
                fmt = item.get("format", "include").lower()
                
                if not val:
                    continue

                if item_type == "industry" or (val.lower() in industry_lookup):
                    matched_val = industry_lookup.get(val.lower(), val)
                    if fmt in result["company_industry"]:
                        append_unique(result["company_industry"][fmt], matched_val)
                    found_industry = True
                    
                    # Fetch subindustries from map based on industry match
                    for entry in self.matcher.subindustry_map:
                        if entry.get("industry", "").lower() == matched_val.lower():
                            if fmt in result["company_sub_industry"]:
                                append_unique(result["company_sub_industry"][fmt], entry["sub_industry"])

        # Rule 3: Other / Subindustry Embedding Search
        # Always process "other" type items via embedding search.
        # Only fall through to embedding search for sector/industry typed items
        # when no direct sector or industry match was found.
        sub_industry_includes = []
        sub_industry_excludes = []
        for item in items:
            val = item.get("value", "").strip()
            item_type = item.get("type", "other").lower()
            fmt = item.get("format", "include").lower()
            
            if not val:
                continue
            
            # Always process "other" items; process sector/industry items only if none matched above
            should_search = (
                item_type == "other"
                or (item_type == "sector" and not found_sector)
                or (item_type == "industry" and not found_industry)
            )
            
            if should_search:
                heading_matches = self.matcher.find_heading_matches(val, k=5)
                validated_matches = await self._validate_matches_with_llm(val, heading_matches, top_n=3)
                
                if validated_matches:
                    # Expand subsectors for ALL validated matches
                    for validated_heading, _ in validated_matches:
                        subsectors = self.matcher.alias_map.get(validated_heading, [])
                        for match in subsectors:
                            if fmt == "exclude":
                                append_unique(sub_industry_excludes, match)
                            else:
                                append_unique(sub_industry_includes, match)
            
        # Ensure we return expanded subsectors for the validated headings
        for sub in sub_industry_includes:
            append_unique(result["company_sub_industry"]["include"], sub)
        for sub in sub_industry_excludes:
            append_unique(result["company_sub_industry"]["exclude"], sub)

        return [result]
