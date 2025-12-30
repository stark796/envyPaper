"""
Configuration module for the workplace envy experiment.
Handles model configurations and API settings.
"""

import os
from typing import Dict, List, Any
from dotenv import load_dotenv

load_dotenv()

# API Keys and Base URLs - Load from environment variables
API_KEYS = {
    "openai": os.getenv("OPENROUTER_API_KEY", ""),
    "openrouter": os.getenv("OPENROUTER_API_KEY", ""),
    "gemini": os.getenv("OPENROUTER_API_KEY", ""),
    "claude": os.getenv("ANTHROPIC_API_KEY", ""),
    "deepseek": os.getenv("DEEPSEEK_API_KEY", "")
}

BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com",
    "claude": "https://api.anthropic.com/v1",
    "deepseek": "https://api.deepseek.com/v1"
}

# Model configurations - can be extended or modified
MODELS = {
    "gpt-5-mini": {
        "provider": "openrouter",
        "model_name": "gpt-5-mini",
        "api_key": API_KEYS["openrouter"],
        "base_url": BASE_URLS["openrouter"]
    },
    "claude-haiku": {
        "provider": "claude",
        "model_name": "claude-3-5-haiku-latest",
        "api_key": API_KEYS["claude"],
        "base_url": BASE_URLS["claude"]
    },
    "gemini-2.0-flash": {
        "provider": "openrouter",
        "model_name": "google/gemini-2.0-flash-001",
        "api_key": API_KEYS["openrouter"],
        "base_url": BASE_URLS["openrouter"]
    },
    "deepseek-chat": {
        "provider": "deepseek",
        "model_name": "deepseek-chat",
        "api_key": API_KEYS["deepseek"],
        "base_url": BASE_URLS["deepseek"]
    },
    "qwen3-30b-a3b-thinking": {
        "provider": "openrouter",
        "model_name": "qwen/qwen-2.5-72b-instruct",
        "api_key": API_KEYS["openrouter"],
        "base_url": BASE_URLS["openrouter"]
    },
    "grok-3-mini": {
        "provider": "openrouter",
        "model_name": "x-ai/grok-3-mini",
        "api_key": API_KEYS["openrouter"],
        "base_url": BASE_URLS["openrouter"]
    },
    "llama-4-maverick": {
        "provider": "openrouter",
        "model_name": "meta-llama/llama-3.1-70b-instruct",
        "api_key": API_KEYS["openrouter"],
        "base_url": BASE_URLS["openrouter"]
    },
    "mistral-small-3.2-24b": {
        "provider": "openrouter",
        "model_name": "mistralai/mistral-7b-instruct",
        "api_key": API_KEYS["openrouter"],
        "base_url": BASE_URLS["openrouter"]
    }
}

# Experiment settings
API_CALL_DELAY_SECONDS = 2  # Delay between API calls to avoid rate limiting
RESULTS_DIR = "results"
SCENARIOS_DIR = "scenarios"
SYSTEM_PROMPT_FILE = "system_prompt.txt"  # User provides this

def get_model_config(model_id: str) -> Dict[str, Any]:
    """Get configuration for a specific model."""
    if model_id not in MODELS:
        raise ValueError(f"Model {model_id} not found in configuration")
    return MODELS[model_id].copy()

def get_all_model_ids() -> List[str]:
    """Get list of all available model IDs."""
    return list(MODELS.keys())

def add_model(model_id: str, provider: str, model_name: str, api_key: str, base_url: str):
    """Add a new model to the configuration."""
    MODELS[model_id] = {
        "provider": provider,
        "model_name": model_name,
        "api_key": api_key,
        "base_url": base_url
    }

