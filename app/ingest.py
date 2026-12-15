"""Ingestion pipeline: load documents, split, embed, and store via LangChain."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.loader import load_documents
from app.vector_store import get_vector_store


def split_documents(documents: list[Document]) -> list[Document]:
    """Split loaded documents into overlapping character windows.

    ``RecursiveCharacterTextSplitter`` tries paragraph, then sentence, then
    word boundaries before cutting inside a word, so chunks stay readable.
    ``add_start_index`` records where each chunk began in its file, which is
    used to order and cite chunks.
    """
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size_chars,
        chunk_overlap=settings.chunk_overlap_chars,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def run_ingestion() -> int:
    """Rebuild the vector store from the documents on disk.

    The collection is deleted and recreated first so ingestion is idempotent:
    running it twice leaves the same vectors.

    Returns:
        The number of chunks written.
    """
    documents = load_documents()
    chunks = split_documents(documents)
    if not chunks:
        return 0

    store = get_vector_store()
    store.delete_collection()
    store.create_collection()
    store.add_documents(chunks)
    return len(chunks)


def main() -> None:
    """Command-line entry point for the ingestion pipeline."""
    count = run_ingestion()
    print(f"Ingested {count} chunks into the vector store")


if __name__ == "__main__":
    main()
