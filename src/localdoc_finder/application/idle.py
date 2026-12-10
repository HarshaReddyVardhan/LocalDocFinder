"""Idle gate (on top of power): CPU quiet, no user input, GPU free, nothing fullscreen, no chat."""

import time
from collections.abc import Callable
from typing import Protocol

from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.settings import IdleSettings

REASON_CPU = "cpu busy"
REASON_USER = "user active"
REASON_FULLSCREEN = "fullscreen app"
REASON_CHAT = "chat active"
REASON_RETURNED = "user returned"


class ActivityProbe(Protocol):
    """Machine activity signals; replaced by fakes in tests."""

    def cpu_percent(self) -> float: ...

    def seconds_since_input(self) -> float: ...

    def fullscreen_app_active(self) -> bool: ...

    def gpu_utilization(self) -> int | None: ...

    def gpu_free_vram_mb(self) -> int | None: ...


class IdleGate:
    """Decides whether a worker may start (full gate) or continue (cheap re-check)."""

    def __init__(
        self,
        power: PowerGate,
        settings: IdleSettings,
        probe: ActivityProbe,
        clock: Callable[[], float] = time.monotonic,
        chat_active: Callable[[], bool] = lambda: False,
    ) -> None:
        self._power = power
        self._settings = settings
        self._probe = probe
        self._clock = clock
        self._chat_active = chat_active
        self._cpu_quiet_since: float | None = None

    def update(self) -> None:
        """Sample AC state and CPU load; call every few seconds."""
        self._power.update()
        if self._probe.cpu_percent() < self._settings.cpu_percent:
            if self._cpu_quiet_since is None:
                self._cpu_quiet_since = self._clock()
        else:
            self._cpu_quiet_since = None

    @property
    def on_ac(self) -> bool:
        return self._power.on_ac

    def ready(self, allow_battery: bool = False) -> tuple[bool, str]:
        """May a worker start now? Returns ``(ok, reason when not)``."""
        reason = self._start_blocker(allow_battery)
        return not reason, reason

    def _cpu_not_quiet(self) -> bool:
        quiet = self._cpu_quiet_since
        return quiet is None or self._clock() - quiet < self._settings.cpu_seconds

    def _user_recently_active(self) -> bool:
        return self._probe.seconds_since_input() < self._settings.no_input_seconds

    def _start_blocker(self, allow_battery: bool) -> str:
        ok, reason = self._power.ready_to_index(allow_battery)
        if not ok:
            return reason
        checks = (
            (self._cpu_not_quiet, REASON_CPU),
            (self._user_recently_active, REASON_USER),
            (self._probe.fullscreen_app_active, REASON_FULLSCREEN),
            (self._chat_active, REASON_CHAT),
        )
        for blocked, why in checks:
            if blocked():
                return why
        util = self._probe.gpu_utilization()
        if util is not None and util > self._settings.gpu_max_util_percent:
            return f"gpu busy ({util}%)"
        return ""

    def worker_may_continue(
        self, allow_battery: bool = False, respect_activity: bool = True
    ) -> tuple[bool, str]:
        """Cheap check before every batch: power, chat, then user activity.

        The worker itself burns CPU, so the CPU-quiet test is not repeated here.
        """
        reason = self._continue_blocker(allow_battery, respect_activity)
        return not reason, reason

    def _continue_blocker(self, allow_battery: bool, respect_activity: bool) -> str:
        ok, reason = self._power.may_continue_indexing(allow_battery)
        if not ok:
            return reason
        if self._chat_active():
            return REASON_CHAT
        if not respect_activity:
            return ""
        if self._probe.seconds_since_input() < self._settings.worker_yield_input_seconds:
            return REASON_RETURNED
        if self._probe.fullscreen_app_active():
            return REASON_FULLSCREEN
        return self._gpu_memory_blocker()

    def _gpu_memory_blocker(self) -> str:
        free = self._probe.gpu_free_vram_mb()
        if free is not None and free < self._settings.min_free_vram_mb:
            return f"gpu memory low ({free} MB free)"  # something else needs the card
        return ""
