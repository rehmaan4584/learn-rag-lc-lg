"""Request and response models for the query API."""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """A question about the company knowledge base."""

    question: str = Field(min_length=1, description="The question to answer.")
    top_k: int | None = Field(
        default=None, ge=1, description="Override the number of chunks retrieved."
    )
    category: str | None = Field(
        default=None, description="Restrict retrieval to one category."
    )


class SourceChunk(BaseModel):
    """A retrieved chunk that supports the generated answer."""

    source: str
    title: str
    category: str
    owner: str
    start_index: int | None = Field(
        default=None, description="Character offset of the chunk in its file."
    )
    score: float


class QueryResponse(BaseModel):
    """The grounded answer plus the chunks it was built from."""

    answer: str
    sources: list[SourceChunk]
