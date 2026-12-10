"""What the registry resolved for a role, and how model names are compared.

Kept apart from the registry so ``advice`` can describe resolutions without importing it.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Resolution:
    role: str
    model: str | None
    reason: str


def canonical(name: str) -> str:
    """The model name without Ollama's implicit ``:latest`` tag."""
    return name.removesuffix(":latest")
