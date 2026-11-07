"""Read synthetic company documents from disk with their source metadata."""

from dataclasses import dataclass
from pathlib import Path

DOCUMENTS_DIR = Path(__file__).resolve().parents[1] / "data" / "documents"


@dataclass(frozen=True)
class SourceDocument:
    """One knowledge-base document plus the metadata used for citations."""

    source: str
    title: str
    category: str
    owner: str
    text: str


def _parse_field(text: str, label: str) -> str | None:
    """Return the value of a ``- Label: value`` metadata line, if present."""
    prefix = f"- {label}:"
    for line in text.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def load_documents(directory: Path = DOCUMENTS_DIR) -> list[SourceDocument]:
    """Load every markdown document in ``directory`` sorted by file name.

    Args:
        directory: Folder that contains the generated ``.md`` documents.

    Returns:
        A list of :class:`SourceDocument` with title, category, and owner
        parsed from the document header.

    Raises:
        FileNotFoundError: If the directory does not exist. Run
            ``python -m scripts.generate_docs`` first.
    """
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {directory}. "
            "Run `python -m scripts.generate_docs` first."
        )

    documents: list[SourceDocument] = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = next(
            (line[2:].strip() for line in text.splitlines() if line.startswith("# ")),
            path.stem,
        )
        documents.append(
            SourceDocument(
                source=path.name,
                title=title,
                category=_parse_field(text, "Category") or "general",
                owner=_parse_field(text, "Owner") or "unknown",
                text=text,
            )
        )
    return documents
