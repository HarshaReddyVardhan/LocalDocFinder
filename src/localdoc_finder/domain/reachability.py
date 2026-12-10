"""Memory of an unreachable service, so an outage costs one timeout instead of one per call."""

import threading
import time
from collections.abc import Callable

DEFAULT_COOLDOWN_SECONDS = 30.0


class ReachabilityBreaker:
    """Marks a service down for a cooldown after a connection failure.

    Callers ask ``retry_in()`` before a request: a number means "skip the request, it would only
    wait for a timeout"; ``None`` means go ahead. After the cooldown the next request is let
    through as the probe; ``clear()`` on its success (or ``trip()`` on its failure) decides.
    Safe to share between threads.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
    ) -> None:
        self._clock = clock
        self._cooldown = cooldown_seconds
        self._down_until: float | None = None
        self._lock = threading.Lock()

    def trip(self) -> None:
        """Mark the service down for the cooldown."""
        with self._lock:
            self._down_until = self._clock() + self._cooldown

    def clear(self) -> None:
        """The service answered: forget the outage."""
        with self._lock:
            self._down_until = None

    def retry_in(self) -> float | None:
        """Seconds until requests are allowed again, or ``None`` when they are allowed now."""
        with self._lock:
            if self._down_until is None:
                return None
            remaining = self._down_until - self._clock()
            if remaining <= 0:
                self._down_until = None
                return None
            return remaining
