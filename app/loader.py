"""Read synthetic company documents from disk into LangChain ``Document``s.

A custom reader is kept (instead of the generic LangChain loaders) because our
markdown files carry a small front-matter block that becomes the metadata used
for filtering and for citing sources in answers.
"""

from pathlib import Path

from langchain_core.documents import Document

DOCUMENTS_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"


def _parse_field(text: str, label: str) -> str | None:
    """Return the value of a ``- Label: value`` metadata line, if present."""
    prefix = f"- {label}:"
    for line in text.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def load_documents(directory: Path = DOCUMENTS_DIR) -> list[Document]:
    """Load every markdown document in ``directory`` sorted by file name.

    Args:
        directory: Folder that contains the generated ``.md`` documents.

    Returns:
        One LangChain ``Document`` per file, carrying ``source``, ``title``,
        ``category``, and ``owner`` in its metadata. Empty files are skipped.

    Raises:
        FileNotFoundError: If the directory does not exist. Run
            ``python -m scripts.generate_docs`` first.
    """
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {directory}. "
            "Run `python -m scripts.generate_docs` first."
        )

    documents: list[Document] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = next(
            (line[2:].strip() for line in text.splitlines() if line.startswith("# ")),
            path.stem,
        )
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": path.name,
                    "title": title,
                    "category": _parse_field(text, "Category") or "general",
                    "owner": _parse_field(text, "Owner") or "unknown",
                },
            )
        )
    return documents
