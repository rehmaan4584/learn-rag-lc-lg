"""LangChain PGVector vector store wired to the local Postgres database.

PGVector stores the chunk text, its metadata, and its embedding together and
creates its own tables (``langchain_pg_collection`` and
``langchain_pg_embedding``). Those tables are separate from the raw ``chunks``
table used in Phase 1, and ``collection_name`` groups this project's rows
inside them.
"""

from functools import lru_cache

from langchain_postgres import PGVector

from app.config import get_settings
from app.embeddings import get_embeddings


@lru_cache(maxsize=1)
def get_vector_store() -> PGVector:
    """Return one cached PGVector store for the configured collection."""
    settings = get_settings()
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=settings.collection_name,
        connection=settings.database_url,
        use_jsonb=True,
    )
