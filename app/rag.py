"""The query pipeline: run the LangGraph flow, then map chunks for the API."""

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings

NO_CONTEXT_ANSWER = "I don't know based on the company knowledge base."


class LLMError(RuntimeError):
    """Raised when the language model is not configured or returns nothing."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with the metadata used for citations."""

    source: str
    title: str
    category: str
    owner: str
    start_index: int | None
    content: str
    score: float


_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a company knowledge base assistant. Answer the question "
            "using only the context below. If the context does not contain the "
            f'answer, reply exactly: "{NO_CONTEXT_ANSWER}"',
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def _get_llm() -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model, failing early if no key is configured."""
    settings = get_settings()
    if settings.gemini_api_key is None:
        raise LLMError("GEMINI_API_KEY is not configured")
    return ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=settings.gemini_api_key.get_secret_value(),
        temperature=0,
    )


def _format_docs(documents: list[Document]) -> str:
    """Render retrieved documents into the context block for the prompt."""
    return "\n\n".join(
        f"[{index}] {doc.metadata.get('source')} - {doc.metadata.get('title')}\n"
        f"{doc.page_content}"
        for index, doc in enumerate(documents, start=1)
    )


def _to_chunk(document: Document, score: float) -> RetrievedChunk:
    """Convert a scored LangChain document into a :class:`RetrievedChunk`."""
    metadata = document.metadata
    return RetrievedChunk(
        source=metadata.get("source", "unknown"),
        title=metadata.get("title", "unknown"),
        category=metadata.get("category", "general"),
        owner=metadata.get("owner", "unknown"),
        start_index=metadata.get("start_index"),
        content=document.page_content,
        score=float(score),
    )


def answer_question(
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
    from app.graph import get_graph
    result = get_graph().invoke(
        {
            "question": question,
            "top_k": top_k,
            "category": category,
            "documents": [],
            "scores": [],
            "answer": "",
        }
    )
    chunks = [
        _to_chunk(document, score)
        for document, score in zip(result["documents"], result["scores"])
    ]
    return result["answer"], chunks