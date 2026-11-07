"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings shared by the API and later RAG components."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = None
    gemini_chat_model: str = "gemini-3.8-flash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    database_url: str = "postgresql:///rag_kb?host=/tmp&port=5432"
    top_k: int = 4
    chunk_size: int = 120
    chunk_overlap: int = 24


@lru_cache
def get_settings() -> Settings:
    """Return one cached settings instance for the running application."""
    return Settings()
