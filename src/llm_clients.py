"""OpenRouter LLM client wrappers for the BVRITH College FAQ Chatbot.
"""

import sys
from pathlib import Path
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import config
from src.logger import logger


def create_generation_llm() -> ChatOpenAI:
    """Create the generation LLM client (GPT-4o Mini) for the chatbot RAG chain."""
    if not config.OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is required")
    return ChatOpenAI(
        model=config.GENERATION_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0.1,
        max_tokens=1024,
    )


def create_judge_llm() -> ChatOpenAI:
    """Create the judge LLM client (Claude Sonnet)."""
    return ChatOpenAI(
        model=config.JUDGE_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0.0,
    )


def create_test_gen_llm() -> ChatOpenAI:
    """Create the test generation LLM client (Claude Sonnet)."""
    return ChatOpenAI(
        model=config.TEST_GEN_MODEL,
        openai_api_key=config.OPENROUTER_API_KEY,
        openai_api_base=config.OPENROUTER_BASE_URL,
        temperature=0.7,
    )