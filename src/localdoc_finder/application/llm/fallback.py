"""When a routed cloud call fails, answer locally instead, and say so.

Only a routed cloud call is retried, and only for a failure of the cloud itself. The local
route is strictly more private, so the retry needs no new privacy decision.
"""

import logging
from collections.abc import Callable, Generator, Iterator
from contextlib import closing
from dataclasses import replace
from typing import TypeVar

from localdoc_finder.application.llm.targets import (
    ChatBlockedError,
    ChatTarget,
    ConsentRequiredError,
    NoChatModelError,
)
from localdoc_finder.application.ports.providers import (
    ChatChunk,
    InvalidJsonError,
    ProviderError,
)

logger = logging.getLogger(__name__)

_NOTICE_REASON_MAX = 120  # longest provider error shown in a fallback notice
SWAP_NOTICE = (
    "the embedder and {model} do not fit in memory together, so each answer waits for a model "
    "to load; Settings → Models shows how to avoid it"
)
TOO_BIG_FOR_LOCAL = (
    "this PC cannot run the chat model next to the search model with enough memory to spare; "
    "add a cloud provider in Settings → Cloud & Privacy to answer through it"
)

R = TypeVar("R")
ResolveLocal = Callable[[], ChatTarget]  # the local target for the same role
_FAILURES = (ProviderError, ChatBlockedError)


def swap_notice_text(model: str) -> str:
    return SWAP_NOTICE.format(model=model)


def may_fall_back(target: ChatTarget, exc: Exception) -> bool:
    """Only a routed cloud call, and only for a failure of the cloud itself: not a missing
    consent (the user must be asked), and not unusable output (callers retry that)."""
    if target.local or not target.fallback:
        return False
    return not isinstance(exc, ConsentRequiredError | InvalidJsonError)


def recover(
    target: ChatTarget, exc: Exception, resolve_local: ResolveLocal
) -> tuple[ChatTarget, str] | None:
    """The local target to retry on and the notice for the user, or ``None`` when ``exc`` is not
    one to fall back on. When no local model can answer either (on battery, nothing installed)
    the cloud's own error is the one to show."""
    if not may_fall_back(target, exc):
        return None
    try:
        local = resolve_local()
    except (ChatBlockedError, NoChatModelError) as local_error:
        raise exc from local_error
    reason = " ".join(str(exc).split())
    if len(reason) > _NOTICE_REASON_MAX:
        reason = reason[: _NOTICE_REASON_MAX - 1] + "…"
    logger.info(
        "cloud call failed; answering locally",
        extra={"provider": target.provider.name, "error": type(exc).__name__},
    )
    return local, f"{reason}; answered locally with {local.model}"


def call_with_fallback(
    attempt: Callable[[ChatTarget], R],
    target: ChatTarget,
    resolve_local: ResolveLocal,
    annotate: Callable[[R, str], R],
) -> R:
    """One answer: ``attempt(target)``, else ``attempt`` on the local target, annotated."""
    try:
        return attempt(target)
    except _FAILURES as exc:
        fallback = recover(target, exc, resolve_local)
        if fallback is None:
            raise
        local, notice = fallback
    return annotate(attempt(local), notice)


def stream_with_fallback(
    attempt: Callable[[ChatTarget], Generator[ChatChunk]],
    target: ChatTarget,
    resolve_local: ResolveLocal,
    first_notice: str | None = None,
) -> Iterator[ChatChunk]:
    """Stream ``attempt(target)``; a failure before the first chunk is answered locally, and the
    first chunk then carries the notice. ``first_notice`` marks the first chunk of the normal
    path."""
    streamed = False
    try:
        for chunk in attempt(target):
            yield replace(chunk, notice=first_notice) if first_notice and not streamed else chunk
            streamed = True
        return
    except _FAILURES as exc:
        if streamed:
            raise
        fallback = recover(target, exc, resolve_local)
        if fallback is None:
            raise
        local, notice = fallback
    first = True
    # closing(): cancelling the answer must end the local stream (and free the model) now
    with closing(attempt(local)) as answer:
        for chunk in answer:
            yield replace(chunk, notice=notice) if first else chunk
            first = False
