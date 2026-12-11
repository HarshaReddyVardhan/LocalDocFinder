"""Pure decisions behind Compare: document labels, context budgets and splitting long text.

No I/O and no models here, so every rule is unit-tested on its own. ``core.skills.compare`` does
the loading and the model calls.
"""

import os
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from localdoc_finder.domain.prompts.tokens import estimate_tokens, fit_to_budget

LOCAL_RESERVED_TOKENS = 2000  # system prompt, fence rule and the model's answer, local context
CLOUD_CONTEXT_TOKENS = 100_000  # document text in one cloud request, far under a model's limit
MIN_LOCAL_BUDGET_TOKENS = 1000  # never plan for less than this, whatever num_ctx says
PER_DOCUMENT_OVERHEAD_TOKENS = 30  # a document's label line and fence lines
MIN_EXTRACT_TOKENS = 150  # the shortest notes asked of one document before the final answer
MIN_SHARE_TOKENS = 50  # the least a document keeps when many notes must share the budget
CLOUD_PARALLEL_CALLS = 8  # extraction requests in flight at once for a cloud model
LOCAL_PARALLEL_CALLS = 1  # a local model answers one request at a time
_WORDS_PER_TOKEN = 0.75
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SQUARE_BRACKETS = str.maketrans({"[": "(", "]": ")"})
_TEXT_LABEL = "Text {n}"


def context_budget(local: bool, num_ctx: int, instruction: str) -> int:
    """Tokens of document text one request may carry, after the instruction and the answer."""
    instruction_tokens = estimate_tokens(instruction)
    if local:
        room = num_ctx - LOCAL_RESERVED_TOKENS - instruction_tokens
        return max(MIN_LOCAL_BUDGET_TOKENS, room)
    return max(MIN_LOCAL_BUDGET_TOKENS, CLOUD_CONTEXT_TOKENS - instruction_tokens)


def fits_in_one_request(texts: Sequence[str], budget_tokens: int) -> bool:
    """Whether every document can go into a single request. The boundary is inclusive."""
    total = sum(estimate_tokens(text) + PER_DOCUMENT_OVERHEAD_TOKENS for text in texts)
    return total <= budget_tokens


def extract_tokens_per_document(count: int, budget_tokens: int) -> int:
    """How long each document's notes may be so that all the notes fit in the final request."""
    share = (budget_tokens - count * PER_DOCUMENT_OVERHEAD_TOKENS) // max(count, 1)
    return max(MIN_EXTRACT_TOKENS, share)


def words_for(tokens: int) -> int:
    """The word limit to ask a model for when its notes may take ``tokens``."""
    return max(1, int(tokens * _WORDS_PER_TOKEN))


def split_windows(text: str, window_tokens: int) -> list[str]:
    """``text`` as consecutive pieces of at most ``window_tokens``, cut at paragraph breaks.

    Nothing is dropped: a paragraph longer than a window is cut inside, as a last resort.
    """
    if estimate_tokens(text) <= window_tokens:
        return [text]
    windows: list[str] = []
    current = ""
    for paragraph in _PARAGRAPH_BREAK.split(text):
        if not paragraph.strip():
            continue
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if estimate_tokens(candidate) <= window_tokens:
            current = candidate
            continue
        if current:
            windows.append(current)
        rest = paragraph
        while estimate_tokens(rest) > window_tokens:
            piece, _ = fit_to_budget(rest, window_tokens)
            windows.append(piece)
            rest = rest[len(piece) :]
        current = rest
    if current.strip():
        windows.append(current)
    return windows or [text]


def shrink_to_share(notes: dict[str, str], budget_tokens: int) -> tuple[dict[str, str], bool]:
    """Notes cut evenly until they fit ``budget_tokens`` together; the flag says if any were."""
    total = sum(estimate_tokens(n) + PER_DOCUMENT_OVERHEAD_TOKENS for n in notes.values())
    if total <= budget_tokens:
        return notes, False
    share = max(
        MIN_SHARE_TOKENS,
        (budget_tokens - len(notes) * PER_DOCUMENT_OVERHEAD_TOKENS) // len(notes),
    )
    return {label: fit_to_budget(note, share)[0] for label, note in notes.items()}, True


@dataclass(frozen=True)
class LabelInput:
    """What the labelling needs to know about one source."""

    path: str | None  # a file, or ``None`` for pasted text
    label: str | None = None  # the user's name for pasted text


def path_key(path: str) -> str:
    """A path as Windows compares it: case-insensitive, one separator style, no ``..``."""
    return os.path.normcase(Path(path).resolve())


def _clean(label: str) -> str:
    """One line without square brackets, which delimit a citation."""
    return " ".join(label.translate(_SQUARE_BRACKETS).split())


def _base_label(item: LabelInput, text_number: int) -> str:
    if item.path is not None:
        return _clean(Path(item.path).name) or "document"
    return _clean(item.label or "") or _TEXT_LABEL.format(n=text_number)


def label_sources(items: Sequence[LabelInput]) -> list[str]:
    """A short, unique label per source: the file name, or the pasted text's own label.

    Two files with the same name are told apart by their folder (``offer.pdf (Downloads)``); any
    label still shared gets ``(2)``, ``(3)``... so a citation always names exactly one source.
    """
    text_number = 0
    bases: list[str] = []
    for item in items:
        if item.path is None:
            text_number += 1
        bases.append(_base_label(item, text_number))
    counts = Counter(base.casefold() for base in bases)
    named: list[str] = []
    for item, base in zip(items, bases, strict=True):
        folder = _clean(Path(item.path).parent.name) if item.path is not None else ""
        shared = counts[base.casefold()] > 1
        named.append(f"{base} ({folder})" if shared and folder else base)
    used: set[str] = set()
    unique: list[str] = []
    for label in named:
        candidate, number = label, 1
        while candidate.casefold() in used:
            number += 1
            candidate = f"{label} ({number})"
        used.add(candidate.casefold())
        unique.append(candidate)
    return unique
