"""Configuration management for the BVRITH College FAQ Chatbot.

Reads environment variables from .env file and provides typed configuration
objects for the application components.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""

    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")

    GENERATION_MODEL: str = os.getenv("GENERATION_MODEL", "openai/gpt-4o-mini")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
    JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", "anthropic/claude-sonnet-4-6")
    TEST_GEN_MODEL: str = os.getenv("TEST_GEN_MODEL", "anthropic/claude-sonnet-4-6")

    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    COLLECTION_NAME: str = "bvrith_faq"

    TOP_K_DEFAULT: int = int(os.getenv("TOP_K_DEFAULT", "5"))
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120
    PERFORMANCE_SLA_SECONDS: float = float(os.getenv("PERFORMANCE_SLA_SECONDS", "10.0"))

    GOVERNANCE_ENABLED: bool = os.getenv("GOVERNANCE_ENABLED", "false").lower() in ("true", "1", "yes")

    KNOWLEDGE_BASE_PATH: str = "data/bvrit_college_info.docx"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"


config = Config()