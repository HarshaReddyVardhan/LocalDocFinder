"""Stage timing for slow requests: a stopwatch with an injectable clock, so tests are exact."""

import time
from collections.abc import Callable

_MS_PER_SECOND = 1000


class Stopwatch:
    """Splits elapsed time into named stages. ``lap`` closes the stage that just ended."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._start = clock()
        self._mark = self._start
        self._stages: dict[str, int] = {}

    def lap(self, stage: str) -> int:
        """End the running stage, record it under ``stage`` (repeats add up); returns its ms."""
        now = self._clock()
        elapsed = round((now - self._mark) * _MS_PER_SECOND)
        self._mark = now
        self._stages[stage] = self._stages.get(stage, 0) + elapsed
        return elapsed

    @property
    def total_ms(self) -> int:
        """Milliseconds since the stopwatch started."""
        return round((self._clock() - self._start) * _MS_PER_SECOND)

    @property
    def stages(self) -> dict[str, int]:
        """A copy of the recorded stages, in the order they were first closed."""
        return dict(self._stages)


def log_fields(stages: dict[str, int], total_ms: int) -> dict[str, int]:
    """Stages as ``<stage>_ms`` fields plus ``total_ms``, ready for ``logger.info(extra=...)``."""
    return {**{f"{name}_ms": ms for name, ms in stages.items()}, "total_ms": total_ms}
