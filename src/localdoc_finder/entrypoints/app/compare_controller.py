"""Qt-free logic behind the Compare panel: the instruction, the documents, and a comparison run.

The panel only wires widgets to this. Everything that decides something lives here, so it is
tested without a window: which documents are in, why a row has a warning, when Compare is
enabled, and how a request is prepared and sent.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from localdoc_finder.application.skills.compare import (
    MIN_SOURCES,
    Citation,
    CompareError,
    CompareInput,
    CompareSource,
    SourceInfo,
)
from localdoc_finder.domain.prompts.compare_plan import LabelInput, label_sources
from localdoc_finder.entrypoints.app.assistant import CompareReview, Event, PreparedCompare

# (chip label, text put in the instruction box). One list, so the chips and their tests agree.
STARTER_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "What are the differences?",
        "What are the differences between these documents? List each difference and say which "
        "document says what.",
    ),
    (
        "Which is better for …? Explain why.",
        "Which one is better for …? Explain why, comparing them point by point.",
    ),
    (
        "Does the resume fit the job description? List gaps.",
        "Does the resume fit the job description? List the gaps between what the job asks for "
        "and what the resume shows.",
    ),
    (
        "Summarise what they agree on and where they conflict.",
        "Summarise what these documents agree on and where they conflict. Cite the documents.",
    ),
    (
        "Resume vs job description",
        "Treat one document as the job description and the other(s) as resumes. For each "
        "resume: list each requirement of the job description as Met / Partly / Missing, with "
        "a short quote from the resume as evidence; then give an overall fit (Strong / Fair / "
        "Weak) and the 3 most important gaps. Cite documents by label.",
    ),
)
PLACEHOLDER_MARK = "…"  # in a starter: where the user fills in their own words
PRIVATE_WARNING = (
    "Private: this file is never sent to a cloud model. Switch to the local model or remove it."
)
CITE_SCHEME = "cite"
_ERROR_PREFIX = "Value error, "
_KILOBYTE = 1024
_MARKDOWN_SPECIAL = re.compile(r"([\\\[\]*_`<>])")


class CompareBackend(Protocol):
    """What the controller needs from the assistant service (a fake in tests)."""

    def compare_review(self, sources: list[CompareSource]) -> CompareReview: ...

    def prepare_compare(self, params: CompareInput) -> PreparedCompare: ...

    def compare_events(
        self, prepared: PreparedCompare, remember: bool = False
    ) -> Iterator[Event]: ...


@dataclass(frozen=True)
class SourceRow:
    """One line of the documents list."""

    label: str
    detail: str  # type and size, or "pasted text"
    warning: str  # why it is flagged, or ""
    path: str | None


@dataclass
class AddResult:
    """What adding a batch of paths did, so the panel can say it in one line."""

    added: int = 0
    already_there: int = 0
    problems: list[str] = field(default_factory=list)


def format_size(size: int) -> str:
    if size < _KILOBYTE:
        return f"{size} B"
    if size < _KILOBYTE**2:
        return f"{size / _KILOBYTE:.0f} KB"
    return f"{size / _KILOBYTE**2:.1f} MB"


def _reason(exc: ValidationError) -> str:
    return "; ".join(e["msg"].removeprefix(_ERROR_PREFIX) for e in exc.errors(include_input=False))


def clean_path(text: str) -> str:
    """A path as people paste it: with spaces or quotes (Explorer's "Copy as path") around it."""
    return text.strip().strip("\"'").strip()


class CompareController:
    """The state of one Compare panel. ``prepare`` and ``events`` run on a worker thread."""

    def __init__(self, backend: CompareBackend) -> None:
        self._backend = backend
        self.instruction = ""
        self.sources: list[CompareSource] = []
        self._flags: dict[str, SourceInfo] = {}
        self._review: CompareReview | None = None

    # ------------------------------------------------------------------ instruction
    def set_instruction(self, text: str) -> None:
        self.instruction = text

    def use_starter(self, index: int) -> str:
        """Put starter ``index`` in the instruction box; returns the text now in it."""
        self.instruction = STARTER_PROMPTS[index][1]
        return self.instruction

    # ------------------------------------------------------------------ documents
    def add_paths(self, paths: list[str]) -> AddResult:
        """Add files; a file already in (the same path in other case or form) is skipped."""
        result = AddResult()
        known = {source.key for source in self.sources}
        for raw in paths:
            path = clean_path(raw)
            try:
                source = CompareSource(path=path)
            except ValidationError as exc:
                result.problems.append(f"{path or raw!r}: {_reason(exc)}")
                continue
            if source.key in known:
                result.already_there += 1
                continue
            known.add(source.key)
            self.sources.append(source)
            result.added += 1
        return result

    def add_path_text(self, text: str) -> str | None:
        """A path typed or pasted into "Add path…"; returns the problem, or ``None`` if added."""
        if not clean_path(text):
            return "type or paste the path of a file"
        result = self.add_paths([text])
        if result.problems:
            return result.problems[0]
        return "that file is already in the list" if result.already_there else None

    def add_text(self, label: str, text: str) -> str | None:
        """Pasted text with a name for citations; returns the problem, or ``None`` if added."""
        try:
            source = CompareSource(text=text, label=label.strip() or None)
        except ValidationError as exc:
            return _reason(exc)
        self.sources.append(source)
        return None

    def remove(self, indexes: list[int]) -> None:
        drop = set(indexes)
        self.sources = [s for i, s in enumerate(self.sources) if i not in drop]

    def clear(self) -> None:
        self.sources = []
        self._flags = {}

    def labels(self) -> list[str]:
        return label_sources([LabelInput(s.path, s.label) for s in self.sources])

    def rows(self) -> list[SourceRow]:
        cloud = self._review.cloud if self._review is not None else False
        rows = []
        for source, label in zip(self.sources, self.labels(), strict=True):
            info = self._flags.get(source.key, SourceInfo())
            warning = info.problem or (PRIVATE_WARNING if info.never_send and cloud else "")
            rows.append(SourceRow(label, self._detail(source), warning, source.path))
        return rows

    @staticmethod
    def _detail(source: CompareSource) -> str:
        if source.path is None:
            return f"pasted text, {len(source.text or ''):,} characters"
        path = Path(source.path)
        kind = path.suffix.lstrip(".").upper() or "file"
        try:
            return f"{kind}, {format_size(path.stat().st_size)}"
        except OSError:
            return f"{kind}, unreadable"

    # ------------------------------------------------------------------ route and review
    def review(self) -> CompareReview:
        """Ask where a comparison would go and what is wrong with each source (a worker thread)."""
        asked = list(self.sources)  # the list may change while the backend looks
        review = self._backend.compare_review(asked)
        self._review = review
        self._flags = {s.key: i for s, i in zip(asked, review.infos, strict=True)}
        return review

    @property
    def route(self) -> str:
        return self._review.route if self._review is not None else ""

    def footer(self) -> str:
        count = len(self.sources)
        noun = "document" if count == 1 else "documents"
        parts = [f"{count} {noun}"]
        if self.route:
            parts.append(self.route)
        return " · ".join(parts)

    # ------------------------------------------------------------------ running
    @property
    def can_compare(self) -> bool:
        """The Compare button: something to ask and at least two documents to ask it of."""
        return bool(self.instruction.strip()) and len(self.sources) >= MIN_SOURCES

    def prepare(self) -> PreparedCompare:
        """Load the documents and build the request (a worker thread). Raises ``CompareError``
        with a plain message for anything the user can fix."""
        try:
            params = CompareInput(instruction=self.instruction, sources=list(self.sources))
        except ValidationError as exc:
            raise CompareError(_reason(exc)) from exc
        return self._backend.prepare_compare(params)

    def events(self, prepared: PreparedCompare, remember: bool = False) -> Iterator[Event]:
        return self._backend.compare_events(prepared, remember)


def _escaped(text: str) -> str:
    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def link_labels(text: str, cited: Sequence[Citation]) -> str:
    """Markdown where each ``[label]`` of a cited file becomes a link (``cite:N``) that opens it.

    Pasted texts have no file, so their citations stay plain. A label already written as a link
    or escaped is left alone.
    """
    for number, citation in enumerate(cited):
        if citation.path is not None:
            text = _linked(text, f"[{citation.label}]", number)
    return text


def _linked(text: str, mark: str, number: int) -> str:
    pattern = re.compile(r"(?<!\\)" + re.escape(mark) + r"(?!\()")
    link = f"[{_escaped(mark)}]({CITE_SCHEME}:{number})"
    return pattern.sub(lambda _match: link, text)


def starter_selection(text: str) -> tuple[int, int] | None:
    """Where the user fills in the blank of a starter (the ``…``), so it can be selected."""
    start = text.find(PLACEHOLDER_MARK)
    return (start, start + len(PLACEHOLDER_MARK)) if start >= 0 else None


__all__ = [
    "PRIVATE_WARNING",
    "STARTER_PROMPTS",
    "AddResult",
    "CompareBackend",
    "CompareController",
    "SourceRow",
    "clean_path",
    "format_size",
    "starter_selection",
]
