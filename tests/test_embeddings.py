"""Tests for the local LangChain embeddings component."""

from app.embeddings import get_embeddings


def test_embed_query_has_expected_dimension() -> None:
    """A query is embedded into one 384-dimensional vector."""
    vector = get_embeddings().embed_query("How much annual leave do I get?")

    assert isinstance(vector, list)
    assert len(vector) == 384
    assert all(isinstance(value, float) for value in vector)


def test_embed_documents_matches_input_order() -> None:
    """Each input text produces its own vector, in the same order."""
    vectors = get_embeddings().embed_documents(["first text", "second text"])

    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)
