"""Shared OpenAI-compatible client configuration for all agents.

Imported by main.py and every specialist agent module so the custom client,
API mode, and model are configured once and reused by all agents.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)

# Load .env from the project folder regardless of the current working directory.
load_dotenv(Path(__file__).parent / ".env")

DEFAULT_BASE_URL = "https://api.wokey.ai/v1"
DEFAULT_API_MODE = "chat_completions"
DEFAULT_MODEL = "gpt-6.2-sol"

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL)
OPENAI_API_MODE = os.getenv("OPENAI_API_MODE", DEFAULT_API_MODE).strip().lower()
MODEL = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)

# Per-agent overrides. Any unset variable falls back to OPENAI_MODEL.
ORCHESTRATOR_MODEL = os.getenv("ORCHESTRATOR_MODEL", MODEL).strip()
FINANCIAL_DATA_MODEL = os.getenv("FINANCIAL_DATA_MODEL", MODEL).strip()
NEWS_SENTIMENT_MODEL = os.getenv("NEWS_SENTIMENT_MODEL", MODEL).strip()
RISK_MODEL = os.getenv("RISK_MODEL", MODEL).strip()
VALUATION_MODEL = os.getenv("VALUATION_MODEL", MODEL).strip()
REPORT_WRITER_MODEL = os.getenv("REPORT_WRITER_MODEL", MODEL).strip()

_configured = False


def configure_openai() -> None:
    """Register the shared AsyncOpenAI client and API mode with the Agents SDK."""
    global _configured
    if _configured:
        return

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        # main.check_api_key() prints a friendly error before any agent runs.
        return

    if OPENAI_API_MODE not in {"chat_completions", "responses"}:
        raise ValueError(
            "OPENAI_API_MODE must be 'chat_completions' or 'responses', "
            f"got {OPENAI_API_MODE!r}"
        )

    custom_client = AsyncOpenAI(base_url=OPENAI_BASE_URL, api_key=api_key)
    set_default_openai_client(custom_client, use_for_tracing=False)
    set_default_openai_api(OPENAI_API_MODE)
    set_tracing_disabled(True)
    _configured = True


configure_openai()
