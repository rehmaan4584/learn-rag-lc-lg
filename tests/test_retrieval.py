"""Retrieval tests that run against a real PostgreSQL + pgvector database.

These tests use a separate database (default ``rag_kb_test``) so they never
touch the development data. Set ``TEST_DATABASE_URL`` to point at another
database. If the database is unreachable, the tests are skipped instead of
failing, so the suite still runs on a machine without PostgreSQL.
"""

import os
from collections.abc import Iterator

import psycopg
import pytest
from pgvector import Vector
from pgvector.psycopg import register_vector

from app.db import init_schema
from app.embeddings import embed_texts
from app.retriever import retrieve, search_chunks

TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL", "postgresql:///rag_kb_test?host=/tmp&port=5432"
)
DIMENSIONS = 384

_INSERT = """
    INSERT INTO chunks (source, title, category, owner, chunk_index, content, embedding)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """Yield an empty test database connection, or skip if unavailable."""
    try:
        connection = psycopg.connect(TEST_DATABASE_URL)
        register_vector(connection)
        init_schema(connection)
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM chunks")
        connection.commit()
    except psycopg.Error as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Test database unavailable: {exc}")

    yield connection
    connection.close()


def _sparse_vector(high_index: int, low_index: int) -> list[float]:
    """Return a two-peak vector used to control similarity in tests."""
    vector = [0.0] * DIMENSIONS
    vector[high_index] = 0.9
    vector[low_index] = 0.1
    return vector


def _insert_chunk(
    conn: psycopg.Connection,
    source: str,
    category: str,
    content: str,
    embedding: list[float],
) -> None:
    """Insert one chunk row for the tests."""
    with conn.cursor() as cursor:
        cursor.execute(
            _INSERT, (source, source, category, "owner", 0, content, Vector(embedding))
        )
    conn.commit()


def test_search_chunks_orders_by_similarity(conn: psycopg.Connection) -> None:
    """The chunk closest in meaning to the query is returned first."""
    near = _sparse_vector(high_index=0, low_index=1)
    far = _sparse_vector(high_index=1, low_index=0)
    query = [0.0] * DIMENSIONS
    query[0] = 1.0

    _insert_chunk(conn, "far.md", "hr", "far content", far)
    _insert_chunk(conn, "near.md", "hr", "near content", near)

    results = search_chunks(conn, query, top_k=2)

    assert [result.source for result in results] == ["near.md", "far.md"]
    assert results[0].score > results[1].score


def test_search_chunks_filters_by_category(conn: psycopg.Connection) -> None:
    """The optional category filter restricts which chunks are searched."""
    query = [0.0] * DIMENSIONS
    query[0] = 1.0
    embedding = _sparse_vector(high_index=0, low_index=1)

    _insert_chunk(conn, "leave.md", "hr", "leave content", embedding)
    _insert_chunk(conn, "refund.md", "product", "refund content", embedding)

    filtered = search_chunks(conn, query, top_k=5, category="product")
    unfiltered = search_chunks(conn, query, top_k=5)

    assert [result.source for result in filtered] == ["refund.md"]
    assert len(unfiltered) == 2


def test_retrieve_uses_the_embedding_model(conn: psycopg.Connection) -> None:
    """End-to-end retrieval embeds the question and finds the matching chunk."""
    documents = [
        (
            "leave.md",
            "hr",
            "Full-time employees receive 20 days of paid annual leave each year.",
        ),
        (
            "refund.md",
            "product",
            "Customers may request a refund within 14 days of the first charge.",
        ),
    ]
    for source, category, content in documents:
        _insert_chunk(conn, source, category, content, embed_texts([content])[0])

    results = retrieve(conn, "How many annual leave days do employees get?", top_k=2)

    assert results[0].source == "leave.md"
