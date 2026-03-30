"""
AI Subsector Classification Service

Logic and helper functions for classifying text into sectors, industries, and subindustries.
"""
import os
import json
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path

# Configure logging
logger = logging.getLogger('subsector_service')

# Import the classifier code
from .new_ai_subsector import Config, LLMClient

# Initialize the classifier client
config = Config()
client = LLMClient(config)

def load_json_config(filename: str) -> list:
    """Load JSON configuration from file."""
    try:
        config_path = Path(__file__).parent / 'config' / filename
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading {filename}: {str(e)}")
        return []

# Load default sectors and industries
DEFAULT_SECTORS = load_json_config('sectors.json')
DEFAULT_INDUSTRIES = load_json_config('industries.json')

# Helper functions or additional logic can go here
