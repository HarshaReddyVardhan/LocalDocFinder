"""Base type for every error LocalDoc Finder raises on purpose.

Catching ``LdfError`` separates expected failures (bad settings, a missing model,
refused consent) from programming bugs. Each existing error keeps its built-in base
as well, so callers that catch ``RuntimeError`` or ``ValueError`` behave as before.
"""


class LdfError(Exception):
    """An expected failure that the app reports to the user, or logs and survives."""
