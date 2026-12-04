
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

from src import (
    MongoHandler,
    RedisHandler,
    classify_industry_query,
    classify_intent_signals,
    extract_location_filters,
    generate_conversation_response,
    orchestrator,
    suggest_job_titles,
    transcribe_local,
)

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

# Initialize Services
mongo_handler = MongoHandler()
redis_handler = RedisHandler()

class ChatRequest(BaseModel):
    user_input: str
    conv_id: Optional[str] = None

class ChatResponse(BaseModel):
    conv_id: str
    conversation_response: list
    filter_response: list

class IndustryRequest(BaseModel):
    user_input: str

class LocationRequest(BaseModel):
    user_input: str

class SuggestionRequest(BaseModel):
    user_input: str

class SignalsRequest(BaseModel):
    user_input: str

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

@app.post("/global/industry_filter")
async def global_industry_filter(request: IndustryRequest):
    """
    Classify company activity into sectors, industries, and industry keywords.
    """
    if not request.user_input.strip():
        raise HTTPException(status_code=400, detail="user_input is required")

    try:
        cache_key = redis_handler.generate_tool_key(
            "industry_classifier_sector_catalog_v4", {"user_input": request.user_input}
        )

        cached_response = await redis_handler.get_cache(cache_key)
        if cached_response:
            return cached_response

        result = await classify_industry_query(request.user_input)
        if any(result.get(field, {}).get("include") or result.get(field, {}).get("exclude") for field in result):
            await redis_handler.set_cache(cache_key, result, ttl=1209600)
        return result

    except Exception as e:
        logger.error(f"Error in industry filter endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/global/jobtitle_suggestion")
async def global_jobtitle_suggestion(request: SuggestionRequest):
    """Suggest job-title filters and matching configured level/function filters."""
    if not request.user_input.strip():
        raise HTTPException(status_code=400, detail="user_input is required")
    try:
        cache_key = redis_handler.generate_tool_key(
            "jobtitle_suggestion_v2", {"user_input": request.user_input}
        )
        cached_response = await redis_handler.get_cache(cache_key)
        if cached_response is not None:
            return cached_response
        result = await suggest_job_titles(request.user_input)
        if any(result.get(field, {}).get("include") or result.get(field, {}).get("exclude") for field in result):
            await redis_handler.set_cache(cache_key, result, ttl=1209600)
        return result
    except Exception as e:
        logger.error(f"Error in job-title suggestion endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/global/location_filter")
async def global_location_filter(request: LocationRequest):
    """Extract normalized country, state, and city filters from a location query."""
    if not request.user_input.strip():
        raise HTTPException(status_code=400, detail="user_input is required")

    try:
        cache_key = redis_handler.generate_tool_key(
            "location_filter_api_hierarchy_v3", {"user_input": request.user_input}
        )
        cached_response = await redis_handler.get_cache(cache_key)
        if cached_response is not None:
            return cached_response

        result = await extract_location_filters(request.user_input)
        if result:
            await redis_handler.set_cache(cache_key, result, ttl=1209600)
        return result
    except Exception as e:
        logger.error(f"Error in location filter endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/global/signals_filter")
async def global_signals_filter(request: SignalsRequest):
    """Extract intent category and topic filters from the signal dropdown catalog."""
    if not request.user_input.strip():
        raise HTTPException(status_code=400, detail="user_input is required")

    try:
        cache_key = redis_handler.generate_tool_key(
            "intent_signals_cleaned_catalog_v1", {"user_input": request.user_input}
        )
        cached_response = await redis_handler.get_cache(cache_key)
        if cached_response is not None:
            return cached_response

        result = await classify_intent_signals(request.user_input)
        if any(value.get("include") or value.get("exclude") for value in result.values()):
            await redis_handler.set_cache(cache_key, result, ttl=1209600)
        return result
    except Exception as e:
        logger.error(f"Error in signals filter endpoint: {e}", exc_info=True)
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
