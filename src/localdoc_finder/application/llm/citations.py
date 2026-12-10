"""Markdown links for ``[n]`` citations, so a UI can make them clickable.

Pure text work: the front-end only has to handle a click on a ``cite:N`` link.
"""

import re
from collections.abc import Collection

from localdoc_finder.application.llm.rag import Source

CITE_SCHEME = "cite"
_CITATION = re.compile(r"(?<!\\)\[(\d+)\](?!\()")  # not escaped, and not a link's own text
_MARKDOWN_SPECIAL = re.compile(r"([\\\[\]*_`<>])")


def escape_markdown(text: str) -> str:
    """Backslash-escape every character Markdown would treat as formatting."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def link_citations(text: str, sources: Collection[Source]) -> str:
    """Markdown with every ``[n]`` that names a real source turned into a clickable link."""
    known = {source.n for source in sources}

    def link(match: re.Match[str]) -> str:
        number = int(match.group(1))
        if number not in known:
            return match.group(0)
        return f"[\\[{number}\\]]({CITE_SCHEME}:{number})"

    return _CITATION.sub(link, text)


def link_mark(text: str, mark: str, number: int) -> str:
    """Turn each unescaped, not-yet-linked ``mark`` in ``text`` into a ``cite:number`` link."""
    pattern = re.compile(r"(?<!\\)" + re.escape(mark) + r"(?!\()")
    link = f"[{escape_markdown(mark)}]({CITE_SCHEME}:{number})"
    return pattern.sub(lambda _match: link, text)
