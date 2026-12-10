"""Retrieval-augmented answering helpers: pack sources, build the prompt, check citations."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from localdoc_finder.application.extraction.base import KIND_OUTLINE
from localdoc_finder.application.ports.providers import Message
from localdoc_finder.application.search.retrieval import Candidate
from localdoc_finder.application.settings import ChatSettings
from localdoc_finder.domain.models.catalog import ROLE_CHAT, ROLE_CODE_CHAT
from localdoc_finder.domain.prompts.prompt_safety import Fence, fence_for
from localdoc_finder.domain.prompts.tokens import estimate_tokens, fit_to_budget

NOT_FOUND = "Not found in your indexed files."
SOURCE_COLUMNS = [
    "text", "path", "project", "kind", "symbol", "start_line", "end_line", "page", "chunk_hash",
]  # fmt: skip
CODE_KINDS = frozenset({"code", "outline"})

# Small local models follow short imperative rules and the last instruction they read, so the
# citation rule appears in the system message and again after the question.
SYSTEM_PROMPT = (
    "You answer questions about the user's own files using ONLY the numbered sources in the "
    "user message. Rules:\n"
    "1. Give the answer first, in one or two sentences, then any detail.\n"
    "2. End every sentence that states a fact with the source number in square brackets, "
    "like [2]. Use only numbers that exist. Example: Uploads are scanned before saving [2].\n"
    "3. Copy numbers, names, settings and identifiers exactly as written in the sources.\n"
    "4. If the sources answer only part of the question, answer that part with citations "
    "and say what is missing.\n"
    f"5. Only if nothing in the sources is relevant, reply exactly: {NOT_FOUND}\n"
    "6. Never use outside knowledge. Never invent file names, functions or line numbers.\n"
    "7. Refer to documents by file name, never the full path, and do not write your own "
    "Sources list: the app adds it."
)
CITATION_REMINDER = (
    "Answer in one or two sentences, then details. Cite every fact as [n], for example [1] "
    "or [1][3]. Answer what the sources support, even if only in part. If nothing in them is "
    f"relevant, reply exactly: {NOT_FOUND}"
)
_BRACKET = re.compile(r"\[([^\[\]\n]{1,60})\]")
_CITE_ITEM = re.compile(
    r"(?:sources?\s*)?(\d{1,4})(?:\s*[-\N{EN DASH}]\s*(\d{1,4}))?", re.IGNORECASE
)
_CITE_LIST = re.compile(r"\s*[,;]\s*|\s+and\s+", re.IGNORECASE)
_HEADER_TOKENS = 20  # per-source overhead in the prompt
_MIN_SOURCE_TOKENS = 50  # the best source is never cut below this, however small the budget
_UNLIMITED_TOKENS = 10**9


@dataclass(frozen=True)
class Source:
    n: int
    path: str
    project: str
    kind: str
    symbol: str
    start_line: int
    end_line: int
    page: int
    text: str

    @property
    def location(self) -> str:
        if self.page:
            return f"page {self.page}"
        if self.start_line:
            return f"lines {self.start_line}-{self.end_line}"
        return ""

    def reference(self) -> str:
        """``path:line`` (or ``path (page n)``), the form shown to the user."""
        if self.page:
            return f"{self.path} (page {self.page})"
        if self.start_line:
            return f"{self.path}:{self.start_line}"
        return self.path


@dataclass
class _Piece:
    """A chunk being merged with its neighbours."""

    project: str
    kind: str
    symbol: str
    start_line: int
    end_line: int
    page: int
    text: str

    def touches(self, other: "_Piece") -> bool:
        """True if ``other`` is on the same page or in adjacent/overlapping lines.

        A file outline spans the file's lines but is a summary, not those lines; merging it by
        line numbers would drop the real code it overlaps.
        """
        if KIND_OUTLINE in (self.kind, other.kind):
            return False
        if self.page or other.page:
            return bool(self.page) and self.page == other.page
        if not self.end_line or not other.start_line:
            return False
        return other.start_line <= self.end_line + 1

    def absorb(self, other: "_Piece") -> None:
        lines = other.text.splitlines()
        if not other.page:  # overlapping line windows repeat their shared lines
            lines = lines[max(0, self.end_line - other.start_line + 1) :]
        self.text += "\n" + "\n".join(lines)
        self.end_line = max(self.end_line, other.end_line)
        if other.symbol and other.symbol not in self.symbol:
            self.symbol = f"{self.symbol}, {other.symbol}".strip(", ")


def _body(text: str) -> str:
    """Stored chunk text starts with a ``project > path > symbol`` header line; drop it."""
    return text.split("\n", 1)[1] if "\n" in text else text


def _piece(row: dict[str, Any]) -> _Piece:
    return _Piece(
        project=row["project"],
        kind=row["kind"],
        symbol=row["symbol"],
        start_line=int(row["start_line"]),
        end_line=int(row["end_line"]),
        page=int(row["page"]),
        text=_body(row["text"]),
    )


def _merge_neighbours(rows: list[dict[str, Any]]) -> list[_Piece]:
    pieces = sorted((_piece(r) for r in rows), key=lambda p: (p.page, p.start_line))
    merged: list[_Piece] = []
    for piece in pieces:
        if merged and merged[-1].touches(piece):
            merged[-1].absorb(piece)
        else:
            merged.append(piece)
    return merged


def above_floor(candidates: Sequence[Candidate], min_relative: float) -> list[Candidate]:
    """Candidates scoring at least ``min_relative`` of the best score; the best is always kept."""
    if not candidates or min_relative <= 0:
        return list(candidates)
    cutoff = max(c.score for c in candidates) * min_relative
    return [c for c in candidates if c.score >= cutoff]


def _same_text(text: str) -> str:
    """Case- and whitespace-insensitive form, so versioned copies of a file compare equal."""
    return " ".join(text.lower().split())


def build_sources(
    candidates: Sequence[Candidate],
    budget_tokens: int,
    max_docs: int = 8,
    *,
    min_relative_score: float = 0.0,
    max_sources: int | None = None,
) -> list[Source]:
    """Group hits by file, merge neighbouring chunks, and pack the best into the token budget.

    Candidates scoring under ``min_relative_score`` of the best are dropped first, pieces with
    the same text as an earlier one are skipped, and at most ``max_sources`` pieces are kept:
    a small model refuses when the one useful source sits among many unrelated ones.

    A piece that does not fit is skipped, not the end of packing: a smaller, later piece may
    still fit. The best piece is always kept, cut down to the budget if it alone is too big.
    """
    by_path: dict[str, list[dict[str, Any]]] = {}
    # best-first, so file order follows relevance
    for candidate in above_floor(candidates, min_relative_score):
        by_path.setdefault(candidate.row["path"], []).append(candidate.row)
    sources: list[Source] = []
    seen: set[str] = set()
    used = 0
    for path, rows in list(by_path.items())[:max_docs]:
        for piece in _merge_neighbours(rows):
            if max_sources is not None and len(sources) >= max_sources:
                return sources
            key = _same_text(piece.text)
            if key in seen:
                continue
            seen.add(key)
            text = piece.text
            cost = estimate_tokens(text) + _HEADER_TOKENS
            if used + cost > budget_tokens:
                if sources:
                    continue
                text, _ = fit_to_budget(
                    text, max(_MIN_SOURCE_TOKENS, budget_tokens - _HEADER_TOKENS)
                )
                cost = estimate_tokens(text) + _HEADER_TOKENS
            used += cost
            sources.append(
                Source(
                    n=len(sources) + 1,
                    path=path,
                    project=piece.project,
                    kind=piece.kind,
                    symbol=piece.symbol,
                    start_line=piece.start_line,
                    end_line=piece.end_line,
                    page=piece.page,
                    text=text,
                )
            )
    return sources


def sources_for(candidates: Sequence[Candidate], cfg: ChatSettings) -> list[Source]:
    """``build_sources`` with the packing limits from the chat settings."""
    return build_sources(
        candidates,
        cfg.context_token_budget,
        min_relative_score=cfg.source_min_relative_score,
        max_sources=cfg.max_sources,
    )


def unpacked_sources(candidates: Sequence[Candidate]) -> list[Source]:
    """Every candidate's text as sources, without the packing limits: the most an answer built
    from these candidates can contain (what a consent preview must cover)."""
    return build_sources(candidates, _UNLIMITED_TOKENS, max_docs=max(len(candidates), 1))


def is_code_heavy(sources: Sequence[Source]) -> bool:
    return bool(sources) and sum(s.kind in CODE_KINDS for s in sources) * 2 > len(sources)


def role_for_sources(sources: Sequence[Source], *, code_routing: bool) -> str:
    """``code_chat`` for code-heavy context when routing is on, else ``chat``."""
    return ROLE_CODE_CHAT if code_routing and is_code_heavy(sources) else ROLE_CHAT


def format_sources(sources: Sequence[Source], fence: Fence) -> str:
    """Numbered source blocks; each body is fenced so its text is never taken as instructions."""
    blocks = []
    for source in sources:
        where = f" ({source.location})" if source.location else ""
        symbol = f" · {source.symbol}" if source.symbol and source.symbol != "<module>" else ""
        head = f"[{source.n}] {Path(source.path).name}{symbol}{where}"
        blocks.append(f"{head}\n{source.path}\n{fence.wrap(source.text)}")
    return "\n\n".join(blocks)


def build_messages(question: str, sources: Sequence[Source]) -> list[Message]:
    fence = fence_for(*(source.text for source in sources))
    block = format_sources(sources, fence)
    return [
        Message("system", f"{SYSTEM_PROMPT}\n\n{fence.rule}"),
        Message("user", f"Sources:\n\n{block}\n\nQuestion: {question}\n\n{CITATION_REMINDER}"),
    ]


def _bracket_numbers(inner: str, limit: int) -> list[int] | None:
    """Numbers in ``1``, ``1, 2``, ``1-3`` or ``Source 1``; None if the bracket is not a citation.

    A range wider than ``limit`` (the number of sources) is not a citation: it is a year span or
    some other number pair, and expanding it would flood the invalid set.
    """
    numbers: list[int] = []
    for part in _CITE_LIST.split(inner.strip()):
        item = _CITE_ITEM.fullmatch(part.strip())
        if item is None:
            return None
        low = int(item.group(1))
        high = int(item.group(2)) if item.group(2) else low
        if high < low or high - low >= limit:
            return None
        numbers.extend(range(low, high + 1))
    return numbers


def cited_sources(answer: str, sources: Sequence[Source]) -> tuple[list[Source], set[int]]:
    """Sources the answer cites, in citation order, plus any cited numbers that do not exist."""
    by_number = {s.n: s for s in sources}
    order: list[int] = []
    invalid: set[int] = set()
    for match in _BRACKET.finditer(answer):
        numbers = _bracket_numbers(match.group(1), len(sources))
        for number in numbers or []:
            if number not in by_number:
                invalid.add(number)
            elif number not in order:
                order.append(number)
    return [by_number[n] for n in order], invalid


def format_citations(cited: Sequence[Source], *, compact: bool = False) -> str:
    """One line per source with its full path; ``compact`` groups them by file name instead."""
    if compact:
        return _compact_citations(cited)
    return "\n".join(f"[{s.n}] {s.reference()}" for s in cited)


def _escape_markdown(text: str) -> str:
    return re.sub(r"([\\\[\]*_`])", r"\\\1", text)


def _compact_citations(cited: Sequence[Source]) -> str:
    """``- [1] [2] name.pdf — pages 50, 61`` per file, files in first-cited order."""
    groups: dict[str, list[Source]] = {}
    for source in cited:
        groups.setdefault(source.path, []).append(source)
    lines = []
    for path, group in groups.items():
        marks = " ".join(f"[{s.n}]" for s in group)
        line = f"- {marks} {_escape_markdown(Path(path).name)}"
        where = _compact_location(group)
        lines.append(f"{line} — {where}" if where else line)
    return "\n".join(lines)


def _compact_location(group: Sequence[Source]) -> str:
    """``pages 50, 61`` or ``lines 10, 42`` (each in cited order, once), else ``""``."""
    pages = list(dict.fromkeys(s.page for s in group if s.page))
    if pages:
        return f"{'page' if len(pages) == 1 else 'pages'} {', '.join(map(str, pages))}"
    lines = list(dict.fromkeys(s.start_line for s in group if s.start_line))
    if lines:
        return f"{'line' if len(lines) == 1 else 'lines'} {', '.join(map(str, lines))}"
    return ""


def sources_footer(
    cited: Sequence[Source],
    invalid: set[int],
    searched: Sequence[Source],
    *,
    compact: bool = False,
) -> str:
    """Text after an answer: the sources it cited, or a caution and what was searched.

    ``compact`` is for the app: file names grouped, no full paths. The CLI, MCP and eval keep the
    full-path form.
    """
    if cited:
        note = ""
        if invalid:
            numbers = ", ".join(f"[{n}]" for n in sorted(invalid))
            note = f"\n(ignored citations to sources that do not exist: {numbers})"
        return "\n\nSources:\n" + format_citations(cited, compact=compact) + note
    return (
        "\n\n(The answer cited no sources; treat it with caution.)\nSearched:\n"
        + format_citations(searched[:5], compact=compact)
    )
