"""Local text embeddings exposed as a LangChain ``Embeddings`` component.

The vectors are produced on the local machine with ``all-MiniLM-L6-v2`` (ONNX
runtime through fastembed), so there is no API quota and no cost. Implementing
LangChain's ``Embeddings`` interface lets any LangChain vector store use this
model directly, and guarantees the same model embeds both stored chunks and
query text (they must share one vector space).
"""

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from fastembed import TextEmbedding

from app.config import get_settings


class LocalFastEmbedEmbeddings(Embeddings):
    """LangChain embeddings backed by a local fastembed ONNX model."""

    def __init__(self, model_name: str) -> None:
        """Load the ONNX model (downloaded once, then cached on disk)."""
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many documents into 384-dimensional vectors.

        Args:
            texts: The chunks to embed.

        Returns:
            One vector per input text, in the same order.
        """
        return [vector.tolist() for vector in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into one 384-dimensional vector."""
        return next(iter(self._model.embed([text]))).tolist()


@lru_cache(maxsize=1)
def get_embeddings() -> LocalFastEmbedEmbeddings:
    """Return one cached embeddings instance for the running application."""
    return LocalFastEmbedEmbeddings(get_settings().embedding_model)
