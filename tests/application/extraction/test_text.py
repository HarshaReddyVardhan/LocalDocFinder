from pathlib import Path

from localdoc_finder.application.extraction.base import Chunk
from localdoc_finder.application.extraction.text import TITLE_CHARS, document_text, document_title


def test_text_joins_chunks_and_skips_outline_chunks() -> None:
    chunks = [Chunk("one"), Chunk("Heading", kind="outline"), Chunk("two", kind="code")]
    assert document_text(chunks) == "one\ntwo"


def test_text_of_no_chunks_is_empty() -> None:
    assert document_text([]) == ""


def test_title_is_the_first_non_blank_line_stripped() -> None:
    assert document_title("\n  \n  Quarterly plan  \nbody", Path("x/plan.md")) == "Quarterly plan"


def test_title_falls_back_to_the_file_name() -> None:
    assert document_title(" \n\t\n", Path("x/plan.md")) == "plan.md"
    assert document_title("", Path("x/plan.md")) == "plan.md"


def test_title_is_cut_to_the_limit() -> None:
    title = document_title("a" * (TITLE_CHARS + 50), Path("f.txt"))
    assert title == "a" * TITLE_CHARS == "a" * 120
