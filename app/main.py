"""FastAPI application entry point."""

import psycopg
from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.db import connect
from app.llm import LLMError
from app.rag import answer_question
from app.schemas import QueryRequest, QueryResponse, SourceChunk

app = FastAPI(
    title="Company Knowledge Base Assistant",
    description="A learning project for a source-grounded document assistant.",
    version="0.1.0",
)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Report that the API process is responding."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse, tags=["rag"])
def query(request: QueryRequest) -> QueryResponse:
    """Answer a question using retrieved company documents.

    Raises:
        HTTPException: 503 when the database or the language model is
            unavailable, so the caller knows the failure is temporary.
    """
    settings = get_settings()
    top_k = request.top_k or settings.top_k

    try:
        with connect() as conn:
            answer, chunks = answer_question(
                conn, request.question, top_k, request.category
            )
    except psycopg.OperationalError as exc:
        raise HTTPException(
            status_code=503, detail="Vector database is unavailable"
        ) from exc
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return QueryResponse(
        answer=answer,
        sources=[
            SourceChunk(
                source=chunk.source,
                title=chunk.title,
                category=chunk.category,
                owner=chunk.owner,
                chunk_index=chunk.chunk_index,
                score=chunk.score,
            )
            for chunk in chunks
        ],
    )
