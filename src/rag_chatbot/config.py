"""Environment-backed application settings."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from rag_chatbot.exceptions import ConfigurationError

load_dotenv()


def _positive_int(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero.")
    return value


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    llama_cloud_api_key: str = os.getenv("LLAMA_CLOUD_API_KEY", "")
    llama_parse_base_url: str = os.getenv(
        "LLAMA_PARSE_BASE_URL", "https://api.cloud.llamaindex.ai"
    ).rstrip("/")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    chunk_size: int = _positive_int("CHUNK_SIZE", 1200)
    chunk_overlap: int = _positive_int("CHUNK_OVERLAP", 200)
    top_k: int = _positive_int("TOP_K", 4)
    llama_parse_timeout: int = _positive_int("LLAMA_PARSE_TIMEOUT", 600)

    def validate_chunking(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

    def require_groq_key(self) -> str:
        if not self.groq_api_key:
            raise ConfigurationError("GROQ_API_KEY is missing. Add it to the .env file.")
        return self.groq_api_key

    def require_llama_key(self) -> str:
        if not self.llama_cloud_api_key:
            raise ConfigurationError(
                "LLAMA_CLOUD_API_KEY is required for PDF extraction. Add it to .env."
            )
        return self.llama_cloud_api_key
