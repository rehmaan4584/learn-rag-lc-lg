"""Local text embeddings using the all-MiniLM-L6-v2 model.

Embeddings run on the local machine (ONNX runtime, no PyTorch), so there is no
API quota and no cost. The same model must be used for ingested chunks and for
query text, otherwise the two vectors would live in different spaces and could
not be compared.
"""

from collections.abc import Sequence
from functools import lru_cache

from fastembed import TextEmbedding

from app.config import get_settings


@lru_cache(maxsize=1)
def _get_model() -> TextEmbedding:
    """Load and cache the embedding model (loading downloads it on first use)."""
    return TextEmbedding(model_name=get_settings().embedding_model)


def embed_texts(texts: Sequence[str]) -> list[list[float]]:
    """Embed a batch of texts into 384-dimensional vectors.

    Args:
        texts: Texts to embed. An empty sequence returns an empty list.

    Returns:
        One vector per input text, in the same order.
    """
    if not texts:
        return []
    model = _get_model()
    return [vector.tolist() for vector in model.embed(list(texts))]
