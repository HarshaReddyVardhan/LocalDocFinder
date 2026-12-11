"""Qt-free state of the popup's chat: the transcript, what each mode remembers, progress text.

The transcript keeps one entry per question so each answer's ``[n]`` citations open that
answer's own sources, however many turns follow it.
"""

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PureWindowsPath

from localdoc_finder.application.llm.citations import CITE_SCHEME, link_citations
from localdoc_finder.application.llm.rag import Source

TURN_SEPARATOR = "\n\n---\n\n"
FOLLOW_UP_PLACEHOLDER = "Ask a follow-up…"
SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_CITE_LINK = re.compile(r"\(" + CITE_SCHEME + r":(\d+)\)")


def source_title(source: Source) -> str:
    """First line of a source row: "[1] a.py (lines 7-10)"."""
    where = f" ({source.location})" if source.location else ""
    return f"[{source.n}] {PureWindowsPath(source.path).name}{where}"


def merge_sources(groups: Iterable[list[Source]]) -> list[Source]:
    """Every file the conversation used: ``groups`` newest first, one entry per path.

    A file cited again keeps the place (and the passage) of its newest citation.
    """
    seen: set[str] = set()
    merged: list[Source] = []
    for group in groups:
        for source in group:
            key = os.path.normcase(source.path)  # Windows paths differ only in case
            if key not in seen:
                seen.add(key)
                merged.append(source)
    return merged


def elapsed_text(step: str, seconds: int, frame: int = 0) -> str:
    """The status line while waiting: a spinner frame, the step and the seconds so far."""
    spinner = SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]
    return f"{spinner} {step} {max(0, seconds)}s"


def parse_citation(path: str) -> tuple[int | None, int] | None:
    """``"3"`` is source 3 of the newest turn; ``"1.3"`` is source 3 of turn 1. Else None."""
    match = re.fullmatch(r"(?:(\d+)\.)?(\d+)", path)
    if match is None:
        return None
    turn = int(match.group(1)) if match.group(1) is not None else None
    return turn, int(match.group(2))


class ModeMemory:
    """What the query box held in each mode, so a mode switch loses no typing."""

    def __init__(self) -> None:
        self._text: dict[str, str] = {}

    def save(self, mode: str, text: str) -> None:
        self._text[mode] = text

    def recall(self, mode: str) -> str:
        return self._text.get(mode, "")


@dataclass
class Turn:
    question: str = ""
    answer: str = ""
    sources: list[Source] = field(default_factory=list)


class ChatTranscript:
    """The conversation on screen: earlier text (a reopened chat) and one ``Turn`` per question."""

    def __init__(self) -> None:
        self.history = ""
        self.turns: list[Turn] = []
        self.restored: list[Source] = []  # what a reopened chat can still say it used

    def __bool__(self) -> bool:
        return bool(self.history or self.turns)

    def clear(self) -> None:
        self.history = ""
        self.turns = []
        self.restored = []

    def replace_with_history(self, text: str, restored: list[Source] | None = None) -> None:
        self.clear()
        self.history = text
        self.restored = list(restored or [])

    def begin_turn(self, question: str) -> Turn:
        turn = Turn(question)
        self.turns.append(turn)
        return turn

    @property
    def current(self) -> Turn:
        """The newest turn (made on the spot when an answer arrives with no question)."""
        if not self.turns:
            self.turns.append(Turn())
        return self.turns[-1]

    def latest_sources(self) -> list[Source]:
        return self.turns[-1].sources if self.turns else []

    def all_sources(self) -> list[Source]:
        """The files of the whole conversation, newest answer's first, one entry per path."""
        return merge_sources([*(turn.sources for turn in reversed(self.turns)), self.restored])

    def source_for(self, turn: int | None, number: int) -> Source | None:
        """Source ``number`` of ``turn`` (None: the newest turn)."""
        index = len(self.turns) - 1 if turn is None else turn
        if not 0 <= index < len(self.turns):
            return None
        return next((s for s in self.turns[index].sources if s.n == number), None)

    def markdown(self) -> str:
        """Every turn, separated by a rule, with each answer's citations linked to its sources."""
        blocks = [self.history.strip()] if self.history.strip() else []
        last = len(self.turns) - 1
        for index, turn in enumerate(self.turns):
            blocks.append(self._block(index, turn, index == last))
        return TURN_SEPARATOR.join(blocks)

    @staticmethod
    def _block(index: int, turn: Turn, newest: bool) -> str:
        answer = link_citations(turn.answer, turn.sources) if turn.sources else turn.answer
        if not newest:  # an older turn's [n] must not be taken for the newest turn's
            answer = _CITE_LINK.sub(lambda m: f"({CITE_SCHEME}:{index}.{m.group(1)})", answer)
        return _quote(turn.question) + answer


def _quote(question: str) -> str:
    """The user's question as a quiet block quote above its answer (no "You:" label)."""
    lines = question.strip().splitlines()
    return "\n".join(f"> {line}" for line in lines) + "\n\n" if lines else ""
