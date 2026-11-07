"""Split long text into overlapping windows for embedding and retrieval."""


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split ``text`` into word-based windows of ``chunk_size`` with ``overlap``.

    Windows overlap so an idea that straddles a boundary is still readable in at
    least one chunk. ``overlap`` must be smaller than ``chunk_size``; otherwise
    the window would not advance and the loop would never finish.

    Args:
        text: The full document text to split.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of words shared between two neighbouring chunks.

    Returns:
        A list of chunks. Empty input returns an empty list.

    Raises:
        ValueError: If ``chunk_size`` is not positive or ``overlap`` is invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks
