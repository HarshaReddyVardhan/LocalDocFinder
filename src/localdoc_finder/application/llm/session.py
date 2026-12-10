"""The chat session: the ``chat`` lock lease and the local models loaded under it.

Rules from the design:
* a ``chat`` lock in the state DB keeps the indexing worker (and other processes' searches) off
  the GPU while a chat model is loaded;
* a session keeps its model for ``keep_alive`` between follow-ups and ends when it is closed,
  after ``idle_unload_seconds``, when the laptop is unplugged, or when a fullscreen app starts;
* a one-shot call holds the same lock only while it runs.
"""

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from localdoc_finder.application.llm.targets import ChatBlockedError
from localdoc_finder.application.ports.providers import LocalModelServer, ProviderError
from localdoc_finder.application.ports.store import CHAT_LOCK, StateStore
from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.settings import ChatSettings
from localdoc_finder.domain.models.residency import Placement

logger = logging.getLogger(__name__)

REASON_UNPLUGGED = "unplugged"
REASON_FULLSCREEN = "fullscreen app"
REASON_IDLE = "idle"
_LOCK_GRACE_SECONDS = 60
_ONE_SHOT_LEASE_SECONDS = 180  # a one-shot call renews this while it streams
_LEASE_REFRESH_SECONDS = 30  # renew the lock at most this often, not on every token


class ChatSession:
    def __init__(
        self,
        settings: ChatSettings,
        local: LocalModelServer,
        state: StateStore,
        power: PowerGate,
        placement: Callable[[], Placement],
        *,
        clock: Callable[[], float] = time.monotonic,
        fullscreen: Callable[[], bool] = lambda: False,
        owner: str = "app",
    ) -> None:
        self._cfg = settings
        self._local = local
        self._state = state
        self._power = power
        self._placement = placement
        self._clock = clock
        self._fullscreen = fullscreen
        self._owner = owner
        self._loaded: set[str] = set()
        self._last_activity = clock()
        self._pinned_models: dict[str, str] = {}  # role -> model, fixed for one session
        self._lease_ttl = 0.0  # > 0 while this process holds the chat lock
        self._lease_renewed = 0.0
        self._one_shot_calls = 0  # local one-shot calls sharing the chat lock right now
        # Guards the bookkeeping above: the UI, MCP and the idle check call in from different
        # threads. Never held while a model generates.
        self._lock = threading.RLock()
        self.active = False

    @property
    def loaded(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._loaded)

    @property
    def one_shot_calls(self) -> int:
        with self._lock:
            return self._one_shot_calls

    # ------------------------------------------------------------------ pinned models
    def pinned(self, role: str) -> str | None:
        """The model this session already chose for ``role``: no switching mid-chat."""
        with self._lock:
            return self._pinned_models.get(role) if self.active else None

    def pin(self, role: str, model: str) -> str | None:
        """Fix ``model`` for ``role`` during a session and return the one in force. The first
        resolution wins, so parallel callers agree. ``None`` when no session is active."""
        with self._lock:
            return self._pinned_models.setdefault(role, model) if self.active else None

    # ------------------------------------------------------------------ lifecycle
    def begin(self) -> None:
        """Start a session: take the chat lock and clear the embedder off the GPU."""
        ttl = self._cfg.idle_unload_seconds + _LOCK_GRACE_SECONDS
        with self._lock:
            if not self._state.acquire_lock(CHAT_LOCK, self._owner, ttl):
                raise ChatBlockedError("another chat session is active")
            self.active = True
            self._lease_ttl, self._lease_renewed = ttl, self._clock()
            self._last_activity = self._clock()
        self.free_embedder()

    def touch(self) -> None:
        """Record activity: refreshes the idle timer and, at most every 30 s, the lock lease."""
        with self._lock:
            now = self._clock()
            self._last_activity = now
            if self._lease_ttl and now - self._lease_renewed >= _LEASE_REFRESH_SECONDS:
                self._state.acquire_lock(CHAT_LOCK, self._owner, self._lease_ttl)
                self._lease_renewed = now

    def end(self, reason: str = "closed") -> None:
        """Unload every chat model this process loaded and release the lock."""
        logger.info("chat session ended", extra={"reason": reason})
        with self._lock:
            loaded = sorted(self._loaded)
            self._loaded.clear()
            self._pinned_models.clear()
            self.active = False
            if self._one_shot_calls == 0:  # otherwise the last one-shot call releases it
                self._state.release_lock(CHAT_LOCK, self._owner)
                self._lease_ttl = 0.0
        for model in loaded:
            self._local.unload(model)

    def check(self) -> str | None:
        """Poll the unload conditions; ends the session and returns the reason if one applies."""
        with self._lock:
            loaded = bool(self._loaded)
            idle_for = self._clock() - self._last_activity
        if not self.active and not loaded:
            return None
        reason: str | None = None
        if not self._power.local_chat_allowed() and loaded:
            reason = REASON_UNPLUGGED
        elif self._fullscreen():
            reason = REASON_FULLSCREEN
        elif idle_for > self._cfg.idle_unload_seconds:
            reason = REASON_IDLE
        if reason is not None:
            self.end(reason)
        return reason

    # ------------------------------------------------------------------ one-shot calls
    @contextmanager
    def lease(self, *, local: bool) -> Iterator[None]:
        """Hold the chat lock for one local call, so the indexer and the search stay off the GPU.

        A session already holds it; a cloud call does not need it.
        """
        with self._lock:
            held = local and not self.active
            if held:
                # Calls in flight share one lease: the first takes the lock and the last frees
                # it, so one call ending never releases the lock under another still running.
                if self._one_shot_calls == 0:
                    if not self._state.acquire_lock(
                        CHAT_LOCK, self._owner, _ONE_SHOT_LEASE_SECONDS
                    ):
                        raise ChatBlockedError("another chat session is active")
                    self._lease_ttl, self._lease_renewed = _ONE_SHOT_LEASE_SECONDS, self._clock()
                self._one_shot_calls += 1
        try:
            yield
        finally:
            if held:
                self._end_one_shot()

    def _end_one_shot(self) -> None:
        with self._lock:
            self._one_shot_calls -= 1
            if self._one_shot_calls == 0 and not self.active:
                self._lease_ttl = 0.0
                self._state.release_lock(CHAT_LOCK, self._owner)

    # ------------------------------------------------------------------ loaded models
    def free_embedder(self) -> None:
        """Unload the embedder before a local chat model loads, unless both fit together."""
        if self._placement() is Placement.BOTH_LOADED:
            return
        try:
            self._local.unload_embedder()
        except ProviderError:
            logger.debug("llm: embedder unload failed", exc_info=True)

    def remember_loaded(self, model: str) -> None:
        with self._lock:
            self._loaded.add(model)

    def forget_loaded(self, model: str) -> None:
        with self._lock:
            self._loaded.discard(model)
