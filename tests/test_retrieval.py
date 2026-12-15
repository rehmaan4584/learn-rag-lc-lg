"""Retrieval tests that run against a real PostgreSQL + pgvector database.

These tests use a separate database (default ``rag_kb_test``) and a separate
collection, so they never touch the development data. If the database is
unreachable, the tests are skipped instead of failing, so the suite still runs
on a machine without PostgreSQL.
"""

import os

import pytest
from langchain_core.documents import Document
from langchain_postgres import PGVector
from sqlalchemy import create_engine, text

from app.embeddings import get_embeddings

TEST_DATABASE_URL = os.getenv(
    "TEST_DATABASE_URL", "postgresql+psycopg:///rag_kb_test?host=/tmp&port=5432"
)
TEST_COLLECTION = "company_kb_test"

_LEAVE = Document(
    page_content="Full-time employees receive 20 days of paid annual leave each year.",
    metadata={"source": "leave.md", "title": "Leave Policy", "category": "hr"},
)
_REFUND = Document(
    page_content="Customers may request a refund within 14 days of the first charge.",
    metadata={"source": "refund.md", "title": "Refund Policy", "category": "product"},
)


def _skip_if_unreachable() -> None:
    """Skip the test when the test database cannot be reached."""
    try:
        engine = create_engine(TEST_DATABASE_URL)
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Test database unavailable: {exc}")


@pytest.fixture
def store() -> PGVector:
    """Yield a PGVector store with an empty test collection."""
    _skip_if_unreachable()
    vector_store = PGVector(
        embeddings=get_embeddings(),
        collection_name=TEST_COLLECTION,
        connection=TEST_DATABASE_URL,
        use_jsonb=True,
    )
    vector_store.delete_collection()
    vector_store.create_collection()
    yield vector_store
    vector_store.delete_collection()


def test_search_returns_the_closest_document(store: PGVector) -> None:
    """The chunk closest in meaning to the query is returned first."""
    store.add_documents([_LEAVE, _REFUND])

    results = store.similarity_search_with_relevance_scores(
        "How many annual leave days do employees get?", k=2
    )

    assert results
    assert results[0][0].metadata["source"] == "leave.md"


def test_filter_restricts_results_by_category(store: PGVector) -> None:
    """A metadata filter returns only chunks from that category."""
    store.add_documents([_LEAVE, _REFUND])

    results = store.similarity_search(
        "policy details", k=5, filter={"category": {"$eq": "product"}}
    )

    assert [document.metadata["source"] for document in results] == ["refund.md"]


def test_search_without_matches_returns_empty(store: PGVector) -> None:
    """An empty collection yields no results instead of an error."""
    results = store.similarity_search_with_relevance_scores("anything", k=2)

    assert results == []
