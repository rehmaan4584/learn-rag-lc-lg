"""PostgreSQL connection helpers and the pgvector schema definition."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from app.config import get_settings


def _schema_statements(vector_dim: int) -> list[str]:
    """Return the DDL statements that create the pgvector storage."""
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id           BIGSERIAL PRIMARY KEY,
            source       TEXT    NOT NULL,
            title        TEXT    NOT NULL,
            category     TEXT    NOT NULL,
            owner        TEXT    NOT NULL,
            chunk_index  INTEGER NOT NULL,
            content      TEXT    NOT NULL,
            embedding    vector({vector_dim}) NOT NULL
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops)
        """,
    ]


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    """Open a PostgreSQL connection and register the pgvector type adapter.

    The connection is closed when the context manager exits. Use it as::

        with connect() as conn:
            ...
    """
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        yield conn


def init_schema(conn: psycopg.Connection) -> None:
    """Create the pgvector extension, the ``chunks`` table, and its index."""
    settings = get_settings()
    with conn.cursor() as cursor:
        for statement in _schema_statements(settings.embedding_dim):
            cursor.execute(statement)
    conn.commit()
