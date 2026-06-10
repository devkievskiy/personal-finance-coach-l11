"""Central config: load .env, expose models, build the OpenRouter client.

The OpenAI client is wrapped with langsmith's wrap_openai so that when
LangSmith tracing is enabled (Phase 5) the baseline's LLM calls are traced
automatically. When tracing is off it's a harmless no-op.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load homework/.env explicitly (find_dotenv() is unreliable under some runners).
_ENV = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE = os.getenv("OPENROUTER_BASE", "https://openrouter.ai/api/v1")
CHEAP_MODEL = os.getenv("CHEAP_MODEL", "anthropic/claude-haiku-4.5")
SMART_MODEL = os.getenv("SMART_MODEL", "anthropic/claude-sonnet-4.6")

# Default model for the baseline (single agent does the hard reasoning too).
DEFAULT_MODEL = SMART_MODEL

_client = None


def get_client():
    """Lazily build a singleton OpenAI client pointed at OpenRouter."""
    global _client
    if _client is None:
        from openai import OpenAI
        raw = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE,
                     timeout=30.0, max_retries=2)
        try:
            from langsmith.wrappers import wrap_openai
            _client = wrap_openai(raw)
        except Exception:
            _client = raw
    return _client
