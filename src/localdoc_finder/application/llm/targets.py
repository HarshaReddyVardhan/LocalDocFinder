"""What a chat request is sent to, and why one cannot be: the gateway's shared vocabulary.

Kept apart from the gateway so the session and fallback helpers can use these types without
importing the gateway that uses them.
"""

from dataclasses import dataclass
from typing import Protocol

from localdoc_finder.application.ports.providers import ChatProvider
from localdoc_finder.application.power import PowerGate
from localdoc_finder.domain.errors import LdfError


class ChatBlockedError(LdfError, RuntimeError):
    """Chat cannot run right now (for example on battery with no cloud provider)."""


class ConsentRequiredError(ChatBlockedError):
    """A cloud request was made without the user's consent. Never answered locally instead: the
    caller must ask the user, not quietly change where the question goes."""


class NoChatModelError(LdfError, RuntimeError):
    """No installed model can serve the role; the message says what to pull."""


@dataclass(frozen=True)
class ChatTarget:
    role: str
    model: str
    provider: ChatProvider
    local: bool
    # A routed cloud call (not the user's "Answer better") may be answered locally if it fails.
    fallback: bool = False


class TargetRouter(Protocol):
    """Hook for cloud routing (step 9): may replace the local target for a role."""

    def __call__(self, role: str, power: PowerGate) -> ChatTarget | None: ...
