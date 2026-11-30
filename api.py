
import logging
import os
import sys
import asyncio
import json
import aiofiles
import tempfile
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
import uvicorn
from dotenv import load_dotenv
from typing import Optional, List, Dict, Any

# Ensure we can import from src
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from src.agent.orchestrator import orchestrator
from src.global_data.AI_Jobtitle.faiss_jobtitle_matcher import matcher, build_job_title_response
from src.global_data.AI_Subsector.new_ai_subsector import LLMClient as SubsectorClient, Config as SubsectorConfig
from src.utils.audio import transcribe_local
from src.tools.chat import generate_conversation_response
from src.utils.redis_handler import RedisHandler

# Configure logging
log_dir = os.path.join(current_dir, "src", "logs")
os.makedirs(log_dir, exist_ok=True)

logger = logging.getLogger("API")
logger.setLevel(logging.INFO)
logger.propagate = False # Prevent double logging if root is configured

# Clear existing handlers to prevent duplicates on reload
if logger.hasHandlers():
    logger.handlers.clear()

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# File Handler
file_handler = logging.FileHandler(os.path.join(log_dir, "chat.log"))
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# Stream Handler
stream_handler = logging.StreamHandler()
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

load_dotenv()

from src.utils.mongo_handler import MongoHandler

# Initialize Services
mongo_handler = MongoHandler()
redis_handler = RedisHandler()
subsector_client = SubsectorClient(SubsectorConfig())

# Load default subsector configs
def load_json_config(filename: str) -> list:
    """Load JSON configuration from file."""
    try:
        config_path = os.path.join(current_dir, 'src', 'global_data', 'AI_Subsector', 'config', filename)
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading {filename}: {str(e)}")
        return []

DEFAULT_SECTORS = load_json_config('sectors.json')
DEFAULT_INDUSTRIES = load_json_config('industries.json')

class ChatRequest(BaseModel):
    user_input: str
    conv_id: Optional[str] = None

class ChatResponse(BaseModel):
    conv_id: str
    conversation_response: list
    filter_response: list

class JobTitleRequest(BaseModel):
    user_input: str

class SubsectorRequest(BaseModel):
    user_input: str
    company_sector: Optional[List[str]] = None
    company_industry: Optional[List[str]] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Setting up MongoDB TTL index...")
    try:
        await mongo_handler.collection.create_index("updated_at", expireAfterSeconds=86400)
        logger.info("TTL index created successfully.")
    except Exception as e:
        logger.error(f"Failed to create TTL index: {e}")
    yield

app = FastAPI(title="InFynd Global MCP API", lifespan=lifespan)

# Allow all CORS origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _get_last_turn_history_str(history: List[Dict[str, Any]]) -> str:
    """Serialize only the latest turn for conversation-context minimization."""
    if not history:
        return ""

    last_turn = history[-1] if isinstance(history[-1], dict) else {}
    last_user_input = last_turn.get("user_input", "")
    last_ai_output = last_turn.get("ai_output", "")

    if not last_user_input and not last_ai_output:
        return ""

    return json.dumps([{
        "user_input": last_user_input,
        "ai_output": last_ai_output
    }])

@app.post("/global/global_chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Process user query via Global Orchestrator with Session Persistence.
    """
    try:
        conv_id = request.conv_id
        history = []
        current_filters = []
        
        if not conv_id:
             raise HTTPException(status_code=400, detail="conv_id is required")
        
        # 1. Resolve Session
        session = await mongo_handler.get_session(conv_id)
        if session:
             history = session.get("history", [])
             current_filters = session.get("current_filters", [])
        else:
             # Session doesn't exist yet, so history is empty.
             # It will be created upon first update.
             logger.info(f"Session {conv_id} not found. Starting new session.")
             history = []
             current_filters = []

        logger.info(f"Processing query for session {conv_id}: {request.user_input}")
        
        # 2. Orchestrate with History
        result = await orchestrator.process_query(
            request.user_input,
            chat_history=history,
            include_conversation_response=False
        )
        
        # Extract newly generated filters from tools
        new_filters = result.get("filter_response", [])

        # 3. Build finalized filters (merge existing + new) for conversation response generation
        finalized_filters = mongo_handler._merge_filters(
            current_filters,
            new_filters,
            user_input=request.user_input
        )
        history_str = _get_last_turn_history_str(history)
        conv_response = await generate_conversation_response(
            history=history_str,
            current_input=request.user_input,
            filter_results=finalized_filters
        )

        if isinstance(conv_response, dict):
            conv_response = [conv_response]
        elif not isinstance(conv_response, list):
            conv_response = [{"content1": str(conv_response), "followUpQuestion": ""}]

        ai_response_obj = conv_response[0] if conv_response else {}
        ai_text = ai_response_obj.get("content1", "")

        # 4. Persist State
        updated_filters = await mongo_handler.update_session(
            conv_id=conv_id,
            user_input=request.user_input,
            ai_output=ai_text,
            new_filter_response=new_filters
        )
        
        # 5. Return
        return {
            "conv_id": conv_id,
            "conversation_response": conv_response,
            "filter_response": updated_filters 
        }

    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/global/global_ai_job_title")
async def global_ai_job_title(request: JobTitleRequest):
    """
    Classify job titles into include/exclude lists.
    """
    if not request.user_input.strip():
        raise HTTPException(status_code=400, detail="user_input is required")

    try:
        result = await build_job_title_response(matcher, request.user_input)
        return result
    except Exception as e:
        logger.error(f"Error processing job title request: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/global/subindustry_suggestion")
async def global_subindustry_suggestion(request: SubsectorRequest):
    """
    Classify the input text into sectors, industries, and subindustries.
    """
    if not request.user_input.strip():
        raise HTTPException(status_code=400, detail="user_input is required")

    try:
        # Use RedisHandler for caching
        sectors = request.company_sector or DEFAULT_SECTORS
        industries = request.company_industry or DEFAULT_INDUSTRIES
        
        # Deterministic cache key
        cache_key = redis_handler.generate_tool_key("subsector", {
            "user_input": request.user_input,
            "company_sector": sectors,
            "company_industry": industries
        })
        
        cached_response = await redis_handler.get_cache(cache_key)
        if cached_response:
            return cached_response

        # Classification
        result = await subsector_client.classify_prompt(
            request.user_input,
            sectors,
            industries
        )
        
        if not result:
            return {"company_sector": {"include": [], "exclude": []}, "company_industry": {"include": [], "exclude": []}, "company_sub_industry": {"include": [], "exclude": []}}

        final_result = result[0] if isinstance(result, list) and len(result) > 0 else result
        
        # Set cache (14 days as in original service)
        await redis_handler.set_cache(cache_key, final_result, ttl=1209600)
        
        return final_result

    except Exception as e:
        logger.error(f"Error in subindustry suggestion endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/global/transcribe")
async def transcribe_endpoint(audio: UploadFile = File(...)):
    """
    Transcribe uploaded audio file using Google Web Speech API.
    """
    temp_path = None
    try:
        # Create a unique temp file path
        fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd) # Close initially to use with aiofiles
        
        async with aiofiles.open(temp_path, mode="wb") as f:
            content = await audio.read()
            await f.write(content)
        
        try:
            # Run blocking transcription in a separate thread
            text = await asyncio.to_thread(transcribe_local, temp_path)
            return {"success": True, "text": text}
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
                
    except Exception as e:
        logger.error(f"Error in transcribe endpoint: {e}", exc_info=True)
        return {"success": False, "error": str(e)}

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "3080"))
    uvicorn.run(app, host=host, port=port)
