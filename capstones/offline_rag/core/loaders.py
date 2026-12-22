"""Document loaders for the offline RAG core.

Supported formats: ``.txt``, ``.md``/``.markdown``, ``.csv``, ``.html``/``.htm``.
Loaders are strict: unreadable, undecodable or empty files raise
:class:`~core.exceptions.DocumentLoadError` so failures never pass silently
into the index.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterable, Sequence
from html.parser import HTMLParser
from pathlib import Path

from .exceptions import DocumentLoadError
from .models import Document

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "load_directory",
    "load_document",
    "load_paths",
]

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".csv", ".html", ".htm"})

# Preferred column names when a CSV exposes a dedicated text column.
_TEXT_COLUMNS = ("text", "content", "body", "document")

# Encodings tried in order (utf-8-sig strips a BOM when present).
_READ_ENCODINGS = ("utf-8-sig", "utf-8", "cp1258", "latin-1")


class _HTMLTextExtractor(HTMLParser):
    """Stdlib HTML parser that keeps visible text and drops script/style."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "template"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Track block-level line breaks and skip invisible containers."""
        if tag.lower() in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag.lower() in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        """Leave skipped containers when their closing tag arrives."""
        if tag.lower() in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag.lower() in {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        """Collect visible text data."""
        if self._skip_depth == 0 and data.strip():
            self._chunks.append(data)

    def text(self) -> str:
        """Return the extracted text with normalised whitespace."""
        joined = " ".join(self._chunks)
        lines = [line.strip() for line in joined.splitlines()]
        return "\n".join(line for line in lines if line)


def _read_text(path: Path) -> str:
    """Read a text file trying several encodings.

    Args:
        path: File to read.

    Returns:
        Decoded file content (may be empty).

    Raises:
        DocumentLoadError: If the file is missing, not a file, or undecodable.
    """
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise DocumentLoadError(f"File not found: {path}") from exc
    except OSError as exc:
        raise DocumentLoadError(f"Cannot read {path}: {exc}") from exc

    for encoding in _READ_ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentLoadError(
        f"Cannot decode {path} with any of the supported encodings: {', '.join(_READ_ENCODINGS)}"
    )


def _load_html(path: Path, raw_text: str) -> str:
    """Extract visible text from an HTML file.

    Args:
        path: Source path (used in error messages).
        raw_text: Raw HTML content.

    Returns:
        Extracted plain text.

    Raises:
        DocumentLoadError: If the HTML parser fails.
    """
    extractor = _HTMLTextExtractor()
    try:
        extractor.feed(raw_text)
        extractor.close()
    except Exception as exc:  # pragma: no cover - html.parser is very tolerant
        raise DocumentLoadError(f"Failed to parse HTML {path}: {exc}") from exc
    return extractor.text()


def _load_csv(path: Path, raw_text: str) -> str:
    """Convert a CSV file into readable prose.

    If the CSV has a ``text``/``content``/``body``/``document`` column that
    column becomes the body and the remaining columns are rendered as
    ``column: value`` prefixes. Otherwise every cell is rendered that way.

    Args:
        path: Source path (used in error messages).
        raw_text: Raw CSV content.

    Returns:
        Rendered prose for the whole file.

    Raises:
        DocumentLoadError: If the CSV is malformed.
    """
    try:
        rows = list(csv.DictReader(raw_text.splitlines()))
    except csv.Error as exc:
        raise DocumentLoadError(f"Malformed CSV {path}: {exc}") from exc

    lines: list[str] = []
    for row in rows:
        cleaned = {str(k).strip(): (v or "").strip() for k, v in row.items() if k is not None}
        if not any(cleaned.values()):
            continue
        text_col = next((c for c in _TEXT_COLUMNS if cleaned.get(c)), None)
        if text_col is not None:
            prefix_parts = [f"{k}: {v}" for k, v in cleaned.items() if k != text_col and v]
            body = cleaned[text_col]
            lines.append(f"{' | '.join(prefix_parts)}\n{body}" if prefix_parts else body)
        else:
            lines.append(" | ".join(f"{k}: {v}" for k, v in cleaned.items() if v))
    return "\n\n".join(lines)


def load_document(path: str | Path, *, source: str | None = None) -> Document:
    """Load a single supported file into a :class:`~core.models.Document`.

    Args:
        path: Path to a ``.txt``/``.md``/``.csv``/``.html`` file.
        source: Optional citation source override (defaults to ``str(path)``).

    Returns:
        The loaded document (text may contain the file's own markup).

    Raises:
        DocumentLoadError: If the path is missing, unsupported, empty or
            cannot be decoded/parsed.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise DocumentLoadError(f"File not found: {file_path}")
    if not file_path.is_file():
        raise DocumentLoadError(f"Not a file: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file type {suffix!r} for {file_path}; "
            f"supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    raw_text = _read_text(file_path)
    if suffix in {".html", ".htm"}:
        text = _load_html(file_path, raw_text)
    elif suffix == ".csv":
        text = _load_csv(file_path, raw_text)
    else:
        text = raw_text.strip()

    if not text.strip():
        raise DocumentLoadError(f"Empty document: {file_path}")

    resolved = file_path.resolve()
    return Document(
        doc_id=str(resolved),
        source=source if source is not None else str(resolved),
        text=text,
        metadata={
            "filename": file_path.name,
            "extension": suffix.lstrip("."),
        },
    )


def load_directory(
    root: str | Path,
    *,
    recursive: bool = True,
    extensions: Iterable[str] | None = None,
) -> list[Document]:
    """Load every supported document under a directory.

    Args:
        root: Directory to scan.
        recursive: Walk subdirectories when True (default).
        extensions: Override the allowed extension set (with leading dots).

    Returns:
        Documents sorted by path for deterministic ingest order.

    Raises:
        DocumentLoadError: If ``root`` is not a directory, or if any candidate
            file fails to load (strict — errors never pass silently).
    """
    directory = Path(root)
    if not directory.exists():
        raise DocumentLoadError(f"Directory not found: {directory}")
    if not directory.is_dir():
        raise DocumentLoadError(f"Not a directory: {directory}")

    allowed = (
        frozenset(ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions)
        if extensions is not None
        else SUPPORTED_EXTENSIONS
    )

    walker = directory.rglob("*") if recursive else directory.glob("*")
    candidates = sorted(p for p in walker if p.is_file() and p.suffix.lower() in allowed)
    return [load_document(path) for path in candidates]


def load_paths(paths: Sequence[str | Path]) -> list[Document]:
    """Load a mixed list of files and directories.

    Args:
        paths: Files and/or directories to load.

    Returns:
        Documents in the order the inputs were provided (directories expanded
        to their sorted contents).

    Raises:
        DocumentLoadError: If any input is missing or fails to load, or if
            nothing at all could be loaded.
    """
    documents: list[Document] = []
    for entry in paths:
        path = Path(entry)
        if path.is_dir():
            documents.extend(load_directory(path))
        else:
            documents.append(load_document(path))
    if not documents:
        raise DocumentLoadError("No documents to load from the provided paths")
    logger.debug("Loaded %d document(s) from %d path(s)", len(documents), len(paths))
    return documents
