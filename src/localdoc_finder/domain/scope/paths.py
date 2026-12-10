"""One way to compare Windows paths: case-folded, normalised, with a folder-boundary prefix test.

Windows paths are case-insensitive and may mix separators, so every comparison goes through
``path_key`` first. Plain ``startswith`` on a key would also match a sibling (``c:\\data2`` is not
under ``c:\\data``), so folder containment always compares against a prefix ending in a separator.
"""

import os
from pathlib import Path


def path_key(path: str | Path) -> str:
    """``path`` normalised and case-folded, ready for equality and prefix comparison."""
    return os.path.normcase(os.path.normpath(str(path)))


def dir_prefix(path: str | Path) -> str:
    """The key of folder ``path`` plus one separator: files below it start with this string."""
    return path_key(path).rstrip("\\/") + os.sep


def is_under(path: str | Path, folder: str | Path) -> bool:
    """True when ``path`` is ``folder`` itself or lies inside it."""
    key = path_key(path)
    return key == path_key(folder) or key.startswith(dir_prefix(folder))
