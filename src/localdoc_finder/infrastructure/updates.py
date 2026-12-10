"""Self-update through Velopack and GitHub Releases.

``Updater`` finds a newer release, downloads only what changed (delta packages) and then waits
for the user to restart. The Velopack ``UpdateManager`` is injected, so tests never touch the
network and a dev checkout (not installed by Velopack) reports "not installed" instead of failing.
"""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from importlib import resources
from typing import Protocol, cast

from localdoc_finder.application.ports.store import StateStore

logger = logging.getLogger(__name__)

SOURCE_FILENAME = "update_source.txt"  # written by scripts/build.ps1 for release builds
LAST_CHECK_KEY = "last_update_check"
CHECK_INTERVAL_SECONDS = 24 * 60 * 60
DOWNLOADED_PERCENT = 100


class UpdateKind(StrEnum):
    UP_TO_DATE = "up_to_date"
    AVAILABLE = "available"  # a newer release was found; it is downloading or about to
    READY = "ready"  # downloaded; applying needs a restart
    NOT_INSTALLED = "not_installed"  # running from source or an unpacked build
    NOT_CONFIGURED = "not_configured"  # no release source known
    FAILED = "failed"


@dataclass(frozen=True)
class UpdateOutcome:
    kind: UpdateKind
    message: str
    version: str | None = None
    notes: str = ""  # Markdown "what's new" of the downloaded release; empty when there are none
    progress: int | None = None  # download percentage while AVAILABLE


class ReleaseLike(Protocol):
    @property
    def Version(self) -> str: ...  # noqa: N802  # mirrors velopack's attribute names


class UpdateInfoLike(Protocol):
    @property
    def TargetFullRelease(self) -> ReleaseLike: ...  # noqa: N802


class UpdateManagerLike(Protocol):
    """The slice of ``velopack.UpdateManager`` that we use."""

    def get_current_version(self) -> str: ...
    def check_for_updates(self) -> UpdateInfoLike | None: ...
    def download_updates(
        self, update_info: UpdateInfoLike, progress_callback: Callable[[int], None] | None = None
    ) -> None: ...
    def apply_updates_and_restart(self, update: UpdateInfoLike) -> None: ...


ManagerFactory = Callable[[str], UpdateManagerLike]


def velopack_manager(repo_url: str) -> UpdateManagerLike:
    import velopack  # imported late: it loads a native module the watcher never needs

    # velopack's classes are nominal; they have exactly the methods of UpdateManagerLike
    return cast(UpdateManagerLike, velopack.UpdateManager(velopack.GithubSource(repo_url)))


def bundled_source() -> str:
    """The release source baked into this build ("" for a dev checkout)."""
    try:
        return (
            resources.files("localdoc_finder").joinpath(SOURCE_FILENAME).read_text("utf-8").strip()
        )
    except (OSError, ModuleNotFoundError):
        return ""


def resolve_source(configured: str) -> str:
    """The user's ``updates.repo_url`` wins over the one built into the release."""
    return configured.strip() or bundled_source()


Progress = Callable[[int], None]


class Updater:
    """Finds a newer release, downloads it once, and applies it when the user restarts.

    Finding takes seconds; downloading also rebuilds the full package from a delta, which can take
    minutes. The two are separate steps so a caller can say "Version X found" at once, and the
    download is shared: a caller that asks while one runs waits for it and hears its progress
    instead of starting another.
    """

    def __init__(
        self,
        repo_url: str,
        *,
        state: StateStore | None = None,
        factory: ManagerFactory = velopack_manager,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._repo_url = repo_url
        self._state = state
        self._factory = factory
        self._clock = clock
        self._manager: UpdateManagerLike | None = None
        self._found: UpdateInfoLike | None = None
        self._pending: UpdateInfoLike | None = None
        self._percent = 0
        self._listeners: list[Progress] = []
        self._running: threading.Event | None = None  # not None while a download runs
        self._result: UpdateOutcome | None = None  # what the last download ended with
        self._lock = threading.Lock()  # guards the fields above; never held over the network
        self._native = threading.Lock()  # one native check at a time
        self.outcome: UpdateOutcome | None = None

    def due(self) -> bool:
        """True when the last check is more than a day old (or there has never been one)."""
        last = self._state.get_meta(LAST_CHECK_KEY) if self._state else None
        return last is None or self._clock() - float(last) >= CHECK_INTERVAL_SECONDS

    def check(self, progress: Progress | None = None) -> UpdateOutcome:
        """Find a newer release and download it. Never raises: the result says what happened."""
        found = self.find()
        if found.kind is not UpdateKind.AVAILABLE:
            return found
        return self.download(progress)

    def find(self) -> UpdateOutcome:
        """Look for a newer release without downloading it (seconds). Never raises.

        ``AVAILABLE`` means one was found, or is being downloaded right now (see ``progress``).
        """
        return self._guarded(self._find)

    def download(self, progress: Progress | None = None) -> UpdateOutcome:
        """Download what ``find`` reported, or wait for the download already running.

        ``progress`` hears the percentage either way. Never raises.
        """
        return self._guarded(lambda: self._download(progress))

    def _guarded(self, step: Callable[[], UpdateOutcome]) -> UpdateOutcome:
        try:
            return step()
        except Exception as exc:  # the updater's boundary: the native layer raises anything
            logger.exception("updates: unexpected failure")
            return self._finish(
                UpdateOutcome(UpdateKind.FAILED, f"Could not check for updates: {exc}")
            )

    def _find(self) -> UpdateOutcome:
        if not self._repo_url:
            return self._finish(
                UpdateOutcome(UpdateKind.NOT_CONFIGURED, "No update source is set.")
            )
        known = self._known()
        if known is not None:
            return self._finish(known)
        try:
            manager = self._manager or self._factory(self._repo_url)
        except RuntimeError as exc:  # velopack: "not properly installed"
            logger.info("updates: not an installed build (%s)", exc)
            return self._finish(
                UpdateOutcome(UpdateKind.NOT_INSTALLED, "Updates only work in the installed app.")
            )
        self._manager = manager
        return self._finish(self._look(manager))

    def _known(self) -> UpdateOutcome | None:
        """What is true without asking the network: downloaded, or downloading now."""
        with self._lock:
            if self._pending is not None:
                return self._ready(self._pending)
            if self._running is not None and self._found is not None:
                return self._available(self._found, self._percent)
        return None

    def _look(self, manager: UpdateManagerLike) -> UpdateOutcome:
        try:
            with self._native:
                info = manager.check_for_updates()
                version = manager.get_current_version() if info is None else ""
        except (RuntimeError, OSError, ValueError) as exc:  # network down, bad feed, ...
            logger.warning("updates: check failed: %s", exc)
            return UpdateOutcome(UpdateKind.FAILED, f"Could not check for updates: {exc}")
        if info is None:
            return UpdateOutcome(UpdateKind.UP_TO_DATE, f"You are up to date ({version}).", version)
        with self._lock:
            self._found = info
        return self._available(info, 0)

    def _download(self, progress: Progress | None) -> UpdateOutcome:
        with self._lock:
            if self._pending is not None:
                return self._finish(self._ready(self._pending))
            info, manager, running = self._found, self._manager, self._running
            if info is None or manager is None:
                return self._finish(
                    UpdateOutcome(UpdateKind.FAILED, "No update was found to download.")
                )
            if progress is not None:
                self._listeners.append(progress)
            if running is None:
                self._running, self._percent = threading.Event(), 0
        if running is not None:  # another caller is downloading: share its result
            running.wait()
            return self._result or self._available(info, self._percent)
        return self._run_download(manager, info)

    def _run_download(self, manager: UpdateManagerLike, info: UpdateInfoLike) -> UpdateOutcome:
        try:
            manager.download_updates(info, self._report)
        except (RuntimeError, OSError, ValueError) as exc:  # network down, bad package, ...
            logger.warning("updates: download failed: %s", exc)
            return self._end_download(
                UpdateOutcome(UpdateKind.FAILED, f"Could not download the update: {exc}")
            )
        except BaseException:
            self._end_download(UpdateOutcome(UpdateKind.FAILED, "The download stopped."))
            raise
        with self._lock:
            self._pending = info
        return self._end_download(self._ready(info))

    def _end_download(self, outcome: UpdateOutcome) -> UpdateOutcome:
        """Record the result first, then wake the callers waiting for it."""
        self._finish(outcome)
        with self._lock:
            running, self._running, self._result = self._running, None, outcome
            self._listeners.clear()
        if running is not None:
            running.set()
        return outcome

    def _report(self, percent: int) -> None:
        with self._lock:
            self._percent = percent
            listeners = list(self._listeners)
        for listener in listeners:
            listener(percent)

    @staticmethod
    def _available(info: UpdateInfoLike, percent: int) -> UpdateOutcome:
        version = str(info.TargetFullRelease.Version)
        message = (  # past 100%, Velopack is still rebuilding the full package from the delta
            f"Preparing version {version}…"
            if percent >= DOWNLOADED_PERCENT
            else f"Downloading version {version}… {percent}%"
        )
        return UpdateOutcome(UpdateKind.AVAILABLE, message, version, progress=percent)

    @staticmethod
    def _ready(info: UpdateInfoLike) -> UpdateOutcome:
        release = info.TargetFullRelease
        version = str(release.Version)
        notes = str(getattr(release, "NotesMarkdown", "") or "").strip()
        return UpdateOutcome(
            UpdateKind.READY, f"Version {version} is ready. Restart to update.", version, notes
        )

    def _finish(self, outcome: UpdateOutcome) -> UpdateOutcome:
        if self._state is not None and outcome.kind is not UpdateKind.FAILED:
            self._state.set_meta(LAST_CHECK_KEY, str(self._clock()))
        self.outcome = outcome
        return outcome

    def restart_to_update(self) -> None:
        """Apply the downloaded update and relaunch (the process exits)."""
        if self._manager is None or self._pending is None:
            raise RuntimeError("no update has been downloaded")
        self._manager.apply_updates_and_restart(self._pending)
