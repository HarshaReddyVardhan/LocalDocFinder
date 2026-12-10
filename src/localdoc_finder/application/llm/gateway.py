"""LLM gateway: picks the model for a role and owns its GPU lifecycle.

Rules from the design:
* the embedder and the chat model share the GPU only when both fit with headroom
  (``domain.models.residency``); otherwise the embedder is unloaded first and queries embed on the
  CPU while a chat session is active, or always when the user chose "embed on the CPU";
* the chat model loads on demand and stays for ``keep_alive`` between follow-ups;
* it is unloaded when the session closes, after ``idle_unload_seconds``, when the laptop is
  unplugged, or when a fullscreen app starts (``ChatSession``);
* a routed cloud call that fails is answered locally (``fallback``).

This class is the facade callers use; the lock lease lives in ``session`` and the cloud-to-local
retry in ``fallback``.
"""

import threading
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import replace
from typing import Any

from localdoc_finder.application.llm.fallback import (
    TOO_BIG_FOR_LOCAL,
    call_with_fallback,
    stream_with_fallback,
    swap_notice_text,
)
from localdoc_finder.application.llm.session import (
    REASON_FULLSCREEN,
    REASON_IDLE,
    REASON_UNPLUGGED,
    ChatSession,
)
from localdoc_finder.application.llm.targets import (
    ChatBlockedError,
    ChatTarget,
    ConsentRequiredError,
    NoChatModelError,
    TargetRouter,
)
from localdoc_finder.application.models.registry import ModelRegistry
from localdoc_finder.application.ports.providers import (
    ChatChunk,
    ChatOptions,
    JsonResult,
    LocalModelServer,
    Message,
    Usage,
)
from localdoc_finder.application.ports.store import CHAT_LOCK, StateStore
from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.settings import ChatSettings
from localdoc_finder.domain.models.catalog import ROLE_CHAT
from localdoc_finder.domain.models.residency import MemoryPlan, Placement, PlacementChoice

# Callers import these from here; they live in ``targets`` and ``session`` so the helpers can use
# them without importing this module.
__all__ = [
    "CHAT_LOCK",
    "REASON_FULLSCREEN",
    "REASON_IDLE",
    "REASON_UNPLUGGED",
    "ChatBlockedError",
    "ChatTarget",
    "ConsentRequiredError",
    "LlmGateway",
    "NoChatModelError",
    "TargetRouter",
]

_PLACEMENT_TTL_SECONDS = 60.0  # the placement is asked on every search: plan it this often


class LlmGateway:
    def __init__(
        self,
        settings: ChatSettings,
        registry: ModelRegistry,
        local: LocalModelServer,
        state: StateStore,
        power: PowerGate,
        *,
        clock: Callable[[], float] = time.monotonic,
        fullscreen: Callable[[], bool] = lambda: False,
        owner: str = "app",
        refresh_seconds: int = 3600,
    ) -> None:
        self._cfg = settings
        self._registry = registry
        self._local = local
        self._power = power
        self._clock = clock
        self._refresh_seconds = refresh_seconds
        self._session = ChatSession(
            settings,
            local,
            state,
            power,
            self.placement,
            clock=clock,
            fullscreen=fullscreen,
            owner=owner,
        )
        # Guards the placement cache: the UI, MCP and the idle check call in from different
        # threads. Never held while a model generates.
        self._lock = threading.RLock()
        self.router: TargetRouter | None = None
        # Whether a role's model may answer on this machine (``ModelRegistry.runs_locally``);
        # when it may not, only the cloud answers.
        self.runs_locally: Callable[[str], bool] = lambda role: True
        # Optional rewrite of what a *local* model is sent (e.g. mask IDs); cloud has its own.
        self.local_filter: Callable[[list[Message]], list[Message]] | None = None
        self.placement_choice = PlacementChoice.AUTO
        self.swap_notice = True  # tell the user once per run that models must swap
        self._swap_noticed = False
        self._placement: tuple[float, Placement] | None = None  # (planned at, placement)

    @property
    def session_active(self) -> bool:
        return self._session.active

    # ------------------------------------------------------------------ model choice
    def target(self, role: str = ROLE_CHAT, *, local_only: bool = False) -> ChatTarget:
        """The model that will serve ``role``, or a clear error.

        ``local_only`` bypasses cloud routing (used for files that must never leave the machine).
        """
        if (
            not local_only
            and self.router is not None
            and (routed := self.router(role, self._power)) is not None
        ):
            return routed
        if not self._power.local_chat_allowed():
            raise ChatBlockedError("on battery: plug in to chat (or configure a cloud provider)")
        if not self.runs_locally(role):
            raise ChatBlockedError(TOO_BIG_FOR_LOCAL)
        if (pinned := self._session.pinned(role)) is not None:
            return ChatTarget(role, pinned, self._local, local=True)  # no mid-chat switch
        self._registry.refresh_if_stale(self._refresh_seconds)  # may reach Ollama: not locked
        resolution = self._registry.resolve(role)
        if resolution.model is None and role != ROLE_CHAT:
            resolution = self._registry.resolve(ROLE_CHAT)
        if resolution.model is None:
            preferred = self._registry.preferences(role)
            hint = preferred[0] if preferred else "qwen3.5:9b"
            raise NoChatModelError(f"no usable chat model; run: ollama pull {hint}")
        model = self._session.pin(role, resolution.model) or resolution.model
        return ChatTarget(role, model, self._local, local=True)

    def will_use_cloud(self, role: str = ROLE_CHAT) -> bool:
        """Whether a request for ``role`` would go to the cloud right now (never raises)."""
        try:
            return not self.target(role).local
        except (ChatBlockedError, NoChatModelError):
            return False

    def cloud_destination(self, role: str = ROLE_CHAT) -> str | None:
        """``Provider / model`` when the request would go to the cloud, else ``None``."""
        if not self.will_use_cloud(role):
            return None
        describe = getattr(self.router, "destination", None)
        destination = describe(role) if callable(describe) else None
        return str(destination) if destination is not None else None

    def estimate_cost(self, role: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Estimated USD for a request of this size; 0 for local models and unknown prices."""
        try:
            target = self.target(role)
        except (ChatBlockedError, NoChatModelError):
            return 0.0
        if target.local:
            return 0.0
        return target.provider.estimate_cost(target.model, Usage(prompt_tokens, completion_tokens))

    def options(self, *, session: bool) -> ChatOptions:
        """Request options: sessions keep the model warm, one-shot calls unload right after."""
        return ChatOptions(
            num_ctx=self._cfg.num_ctx,
            temperature=self._cfg.temperature,
            keep_alive=self._cfg.keep_alive if session else 0,
        )

    # ------------------------------------------------------------------ memory placement
    def memory_plan(self) -> MemoryPlan:
        """Where the embedder lives while the chat model is loaded, with the numbers behind it."""
        chat_local = not self.will_use_cloud(ROLE_CHAT)
        return self._registry.memory_plan(chat_local=chat_local, choice=self.placement_choice)

    def placement(self) -> Placement:
        """The current plan's placement, re-planned at most every minute (and after a change)."""
        now = self._clock()
        with self._lock:
            cached = self._placement
        if cached is not None and now - cached[0] < _PLACEMENT_TTL_SECONDS:
            return cached[1]
        placement = self.memory_plan().placement
        with self._lock:
            self._placement = (now, placement)
        return placement

    def forget_placement(self) -> None:
        """Plan again on the next call (models or settings changed)."""
        with self._lock:
            self._placement = None

    # ------------------------------------------------------------------ session lifecycle
    def begin_chat(self) -> None:
        """Start a session: take the chat lock and clear the embedder off the GPU."""
        self._session.begin()

    def touch(self) -> None:
        """Record activity: refreshes the idle timer and, at most every 30 s, the lock lease."""
        self._session.touch()

    def end_chat(self, reason: str = "closed") -> None:
        """Unload every chat model this gateway loaded and release the lock."""
        self._session.end(reason)

    def check(self) -> str | None:
        """Poll the unload conditions; ends the session and returns the reason if one applies."""
        return self._session.check()

    # ------------------------------------------------------------------ calls
    def _for_local(self, messages: list[Message]) -> list[Message]:
        return self.local_filter(messages) if self.local_filter is not None else messages

    def prewarm(self, role: str = ROLE_CHAT) -> None:
        """Start loading the model while the user is still typing."""
        target = self.target(role)
        if target.local:
            self._session.free_embedder()
            self._local.prewarm(target.model, self.options(session=True))
            self._session.remember_loaded(target.model)

    def stream(
        self,
        messages: list[Message],
        role: str = ROLE_CHAT,
        *,
        session: bool = False,
        local_only: bool = False,
        target: ChatTarget | None = None,
    ) -> Iterator[ChatChunk]:
        """Stream a reply. Pass ``target`` (from ``target()``) to send to exactly the model that a
        privacy decision was made for, rather than resolving the route a second time.

        A routed cloud call that fails before its first chunk is answered by the local model; the
        first chunk then carries a ``notice`` saying so.
        """
        target = target or self.target(role, local_only=local_only)
        yield from stream_with_fallback(
            lambda chosen: self._stream_target(messages, chosen, session),
            target,
            lambda: self.target(role, local_only=True),
            self._swap_notice(target),
        )

    def _swap_notice(self, target: ChatTarget) -> str | None:
        """Once per run, the first local answer that has to swap models says so."""
        if not target.local or not self.swap_notice or self._swap_noticed:
            return None
        if self.placement() is not Placement.SWAP:
            return None
        self._swap_noticed = True
        return swap_notice_text(target.model)

    def _stream_target(
        self, messages: list[Message], target: ChatTarget, session: bool
    ) -> Generator[ChatChunk]:
        if target.local:
            self._session.free_embedder()
            self._session.remember_loaded(target.model)
            messages = self._for_local(messages)
        options = self.options(session=session)
        try:
            with self._session.lease(local=target.local):
                for chunk in target.provider.stream_chat(messages, target.model, options):
                    self.touch()
                    yield chunk
        finally:
            if not session and target.local:
                self._session.forget_loaded(target.model)  # keep_alive=0 already unloaded it

    def chat_json(
        self,
        messages: list[Message],
        schema: dict[str, Any],
        role: str = ROLE_CHAT,
        *,
        session: bool = False,
        local_only: bool = False,
        target: ChatTarget | None = None,
    ) -> JsonResult:
        """One JSON answer; a failed routed cloud call is answered locally (see ``stream``)."""
        target = target or self.target(role, local_only=local_only)
        return call_with_fallback(
            lambda chosen: self._json_target(messages, schema, chosen, session),
            target,
            lambda: self.target(role, local_only=True),
            lambda result, notice: replace(result, notice=notice),
        )

    def _json_target(
        self, messages: list[Message], schema: dict[str, Any], target: ChatTarget, session: bool
    ) -> JsonResult:
        if target.local:
            self._session.free_embedder()
            self._session.remember_loaded(target.model)
            messages = self._for_local(messages)
        with self._session.lease(local=target.local):
            result = target.provider.chat_json(
                messages, target.model, schema, self.options(session=session)
            )
        self.touch()
        if not session and target.local:
            self._session.forget_loaded(target.model)
        return result
