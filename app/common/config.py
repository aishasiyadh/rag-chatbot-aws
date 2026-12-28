"""Settings, read once from environment variables.

Locally the values come from a git-ignored .env file in the repo root. On AWS
Lambda (Phase 4) they come from the function's environment, so the code is the
same in both places.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is a local convenience, not needed on Lambda
        return
    load_dotenv(env_file, override=False)


@dataclass(frozen=True)
class Settings:
    database_url: str
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    chunk_tokens: int = 400
    chunk_overlap: int = 50
    top_k: int = 5
    # Below this cosine similarity the bot refuses without calling the LLM.
    # 0.0 disables the check; Phase 5 tunes the value on the eval set.
    min_similarity: float = 0.0
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = ""
    gemini_fallback_model: str = ""
    openrouter_api_key: str = ""
    openrouter_model: str = ""


def load_settings() -> Settings:
    _load_dotenv()
    env = os.environ

    database_url = env.get("DATABASE_URL", "")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set. Copy .env.example to .env and fill it in.")

    return Settings(
        database_url=database_url,
        embedding_model=env.get("EMBEDDING_MODEL", Settings.embedding_model),
        embedding_dim=int(env.get("EMBEDDING_DIM", Settings.embedding_dim)),
        chunk_tokens=int(env.get("CHUNK_TOKENS", Settings.chunk_tokens)),
        chunk_overlap=int(env.get("CHUNK_OVERLAP", Settings.chunk_overlap)),
        top_k=int(env.get("TOP_K", Settings.top_k)),
        min_similarity=float(env.get("MIN_SIMILARITY", Settings.min_similarity)),
        llm_provider=env.get("LLM_PROVIDER", Settings.llm_provider).lower(),
        gemini_api_key=env.get("GEMINI_API_KEY", ""),
        gemini_model=env.get("GEMINI_MODEL", ""),
        gemini_fallback_model=env.get("GEMINI_FALLBACK_MODEL", ""),
        openrouter_api_key=env.get("OPENROUTER_API_KEY", ""),
        openrouter_model=env.get("OPENROUTER_MODEL", ""),
    )
