"""The query pipeline: retrieve context, then answer with the language model."""

import psycopg

from app.llm import generate_text
from app.retriever import RetrievedChunk, retrieve

NO_CONTEXT_ANSWER = "I don't know based on the company knowledge base."

_PROMPT_TEMPLATE = """You are a company knowledge base assistant.
Answer the question using only the context below.
If the context does not contain the answer, reply exactly:
"{fallback}"

Context:
{context}

Question: {question}"""


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Build a grounded prompt that lists the retrieved chunks as context."""
    context = "\n\n".join(
        f"[{index}] {chunk.source} - {chunk.title}\n{chunk.content}"
        for index, chunk in enumerate(chunks, start=1)
    )
    return _PROMPT_TEMPLATE.format(
        fallback=NO_CONTEXT_ANSWER,
        context=context,
        question=question,
    )


def answer_question(
    conn: psycopg.Connection,
    question: str,
    top_k: int,
    category: str | None = None,
) -> tuple[str, list[RetrievedChunk]]:
    """Answer ``question`` from retrieved context.

    Returns:
        A tuple of the answer text and the chunks it was grounded on. When no
        chunk matches, the model is not called and ``NO_CONTEXT_ANSWER`` is
        returned with an empty source list.
    """
    chunks = retrieve(conn, question, top_k, category)
    if not chunks:
        return NO_CONTEXT_ANSWER, []
    answer = generate_text(build_prompt(question, chunks))
    return answer, chunks
