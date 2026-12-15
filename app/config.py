"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings shared by the API and the RAG components."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr | None = None
    gemini_chat_model: str = "gemini-3.5-flash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # LangChain's PGVector needs a SQLAlchemy URL, so the driver is explicit.
    database_url: str = "postgresql+psycopg:///rag_kb?host=/tmp&port=5432"
    # Logical name for this project's vectors inside the shared tables.
    collection_name: str = "company_kb"

    top_k: int = 4
    # Character-based window used by RecursiveCharacterTextSplitter.
    chunk_size_chars: int = 600
    chunk_overlap_chars: int = 100


@lru_cache
def get_settings() -> Settings:
    """Return one cached settings instance for the running application."""
    return Settings()
