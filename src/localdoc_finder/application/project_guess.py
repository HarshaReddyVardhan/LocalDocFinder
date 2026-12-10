"""Guess which project the user is working in from the title of their editor window."""

_EDITOR_TITLES = ("Visual Studio Code", "Cursor", "Windsurf")
_MIN_TITLE_PARTS = 3


def guess_project(title: str) -> str | None:
    """Editor titles look like ``file.py - project - Visual Studio Code``."""
    parts = [p.strip() for p in title.split(" - ")]
    if len(parts) >= _MIN_TITLE_PARTS and parts[-1] in _EDITOR_TITLES:
        return parts[-2]
    return None
