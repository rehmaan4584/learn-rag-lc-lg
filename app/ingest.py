"""Ingestion pipeline: load documents, chunk, embed, and store in pgvector."""

from pgvector import Vector

from app.chunking import chunk_text
from app.config import get_settings
from app.db import connect, init_schema
from app.embeddings import embed_texts
from app.loader import SourceDocument, load_documents

_INSERT = """
    INSERT INTO chunks (source, title, category, owner, chunk_index, content, embedding)
    VALUES (%s, %s, %s, %s, %s, %s, %s)
"""


def build_rows(documents: list[SourceDocument]) -> list[tuple[object, ...]]:
    """Turn documents into ``chunks`` table rows by chunking and embedding."""
    settings = get_settings()
    rows: list[tuple[object, ...]] = []
    for document in documents:
        chunks = chunk_text(
            document.text, settings.chunk_size, settings.chunk_overlap
        )
        for index, (content, embedding) in enumerate(
            zip(chunks, embed_texts(chunks), strict=True)
        ):
            rows.append(
                (
                    document.source,
                    document.title,
                    document.category,
                    document.owner,
                    index,
                    content,
                    Vector(embedding),
                )
            )
    return rows


def run_ingestion() -> int:
    """Rebuild the vector store from the documents on disk.

    The existing contents are deleted first so ingestion is idempotent:
    running it twice leaves the same rows.

    Returns:
        The number of chunks written.
    """
    documents = load_documents()
    rows = build_rows(documents)

    with connect() as conn:
        init_schema(conn)
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM chunks")
            if rows:
                cursor.executemany(_INSERT, rows)

    return len(rows)


def main() -> None:
    """Command-line entry point for the ingestion pipeline."""
    count = run_ingestion()
    print(f"Ingested {count} chunks into the vector store")


if __name__ == "__main__":
    main()
