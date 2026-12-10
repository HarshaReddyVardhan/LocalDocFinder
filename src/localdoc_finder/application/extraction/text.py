"""Whole-document text and title from extracted chunks, one definition for indexing and loading."""

from collections.abc import Iterable
from pathlib import Path

from localdoc_finder.application.extraction.base import KIND_OUTLINE, Chunk

TITLE_CHARS = 120


def document_text(chunks: Iterable[Chunk]) -> str:
    """The chunks' text joined by newlines; outline chunks only repeat headings, so skip them."""
    return "\n".join(c.text for c in chunks if c.kind != KIND_OUTLINE)


def document_title(text: str, path: Path) -> str:
    """A document's title: its first non-blank line, else the file name."""
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return first_line[:TITLE_CHARS] or path.name
