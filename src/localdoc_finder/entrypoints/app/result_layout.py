"""Qt-free rules for a result row: the short folder hint and where the action buttons go."""

from collections.abc import Sequence
from pathlib import PureWindowsPath

HINT_SEPARATOR = " \u203a "  # a single right-pointing angle quote, spaced
COMPACT_BELOW = 520  # px: a narrower row shows the action buttons as icons only
_HOME_PARENTS = frozenset({"users"})  # C:\Users\<name>\... is the same prefix for every file


def folder_hint(path: str, last: int | None = None) -> str:
    """The folders a file sits in, ``Courses, ML 2024, Assignment 2b`` joined by an angle quote.

    The drive and a ``Users\\<name>`` prefix are left out: they say nothing about where a file
    is. The caller elides this text from the left, so the innermost folder always stays.
    """
    windows = PureWindowsPath(path)
    parts = list(windows.parent.parts)
    if parts and parts[0] == windows.anchor:
        parts = parts[1:]
    if len(parts) >= 2 and parts[0].lower() in _HOME_PARENTS:
        parts = parts[2:]
    if last is not None:
        parts = parts[-last:]
    if parts:
        return HINT_SEPARATOR.join(parts)
    return windows.anchor.rstrip("\\/")


def place_line(path: str, project: str) -> str:
    """The row's second line: the folder hint, led by the project when it adds something."""
    hint = folder_hint(path)
    if project and project.lower() not in hint.lower():
        return f"{project}  {hint}" if hint else project
    return hint


def compact_actions(row_width: int) -> bool:
    """True when the row is too narrow for the buttons to carry their labels."""
    return row_width < COMPACT_BELOW


def stack_right(right: int, widths: Sequence[int], gap: int) -> list[int]:
    """Left edge of each box when they are laid in order, the last one ending at ``right``."""
    lefts: list[int] = []
    edge = right
    for width in reversed(widths):
        edge -= width
        lefts.append(edge)
        edge -= gap
    return lefts[::-1]
