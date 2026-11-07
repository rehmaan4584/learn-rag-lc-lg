"""Vector retrieval: find the chunks whose meaning is closest to a question."""

from dataclasses import dataclass

import psycopg
from pgvector import Vector

from app.embeddings import embed_texts


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by a similarity search, with its source and score."""

    source: str
    title: str
    category: str
    owner: str
    chunk_index: int
    content: str
    score: float


_SELECT = """
    SELECT source, title, category, owner, chunk_index, content,
           1 - (embedding <=> %s) AS score
    FROM chunks
"""


def search_chunks(
    conn: psycopg.Connection,
    query_embedding: list[float],
    top_k: int,
    category: str | None = None,
) -> list[RetrievedChunk]:
    """Return the ``top_k`` chunks closest to ``query_embedding``.

    The ``<=>`` operator measures cosine distance, so the smallest distance
    (largest ``1 - distance`` score) is the closest match. An optional
    ``category`` filter narrows the search using the stored metadata.

    Args:
        conn: Open PostgreSQL connection with pgvector registered.
        query_embedding: The embedded question (384 dimensions).
        top_k: Maximum number of chunks to return.
        category: When set, only chunks in this category are considered.

    Returns:
        Matching chunks ordered from most to least similar.
    """
    sql = _SELECT
    vector = Vector(query_embedding)
    params: list[object] = [vector]
    if category is not None:
        sql += " WHERE category = %s"
        params.append(category)
    sql += " ORDER BY embedding <=> %s LIMIT %s"
    params.extend([vector, top_k])

    with conn.cursor() as cursor:
        cursor.execute(sql, params)
        rows = cursor.fetchall()

    return [
        RetrievedChunk(
            source=row[0],
            title=row[1],
            category=row[2],
            owner=row[3],
            chunk_index=row[4],
            content=row[5],
            score=float(row[6]),
        )
        for row in rows
    ]


def retrieve(
    conn: psycopg.Connection,
    question: str,
    top_k: int,
    category: str | None = None,
) -> list[RetrievedChunk]:
    """Embed ``question`` and return the most similar stored chunks."""
    query_embedding = embed_texts([question])[0]
    return search_chunks(conn, query_embedding, top_k, category)
