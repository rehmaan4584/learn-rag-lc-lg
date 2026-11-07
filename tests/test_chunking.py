"""Tests for the word-based chunking logic."""

import pytest

from app.chunking import chunk_text


def test_short_text_returns_single_chunk() -> None:
    """Text that fits in one window is returned unchanged as one chunk."""
    text = "one two three four"

    chunks = chunk_text(text, chunk_size=10, overlap=2)

    assert chunks == ["one two three four"]


def test_empty_text_returns_no_chunks() -> None:
    """Whitespace-only input produces no chunks."""
    assert chunk_text("   ", chunk_size=10, overlap=2) == []


def test_long_text_is_split_with_overlap() -> None:
    """A long text is split, and neighbouring chunks share the overlap words."""
    words = [f"w{i}" for i in range(20)]

    chunks = chunk_text(" ".join(words), chunk_size=10, overlap=3)

    assert len(chunks) == 3
    assert chunks[0].split() == words[0:10]
    assert chunks[1].split() == words[7:17]
    assert chunks[2].split() == words[14:20]
    # The overlap makes the boundary words appear in two chunks.
    assert set(chunks[0].split()) & set(chunks[1].split()) == set(words[7:10])


def test_chunk_size_greater_than_overlap_is_required() -> None:
    """Overlap that is not smaller than the window is rejected."""
    with pytest.raises(ValueError):
        chunk_text("some words here", chunk_size=5, overlap=5)

    with pytest.raises(ValueError):
        chunk_text("some words here", chunk_size=0, overlap=0)
