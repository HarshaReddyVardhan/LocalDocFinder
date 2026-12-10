"""Background jobs of the popup: each runs one blocking call off the UI thread.

They talk back only through ``_Signals``, so the window never shares state with a pool thread.
"""

import threading
from collections.abc import Callable, Iterator

from PySide6.QtCore import QObject, QRunnable, Signal

from localdoc_finder.entrypoints.app.assistant import AssistantService, Event, Failed
from localdoc_finder.entrypoints.app.controller import SearchService


class _Signals(QObject):
    done = Signal(int, object)  # generation, SearchOutcome
    quick_done = Signal(int, object)  # generation, SearchOutcome of the keyword-only pass
    streamed = Signal(int, object)  # generation, assistant Event
    status = Signal(str)
    # mode-change token, is a cloud provider configured, and where it would send ("" if none)
    cloud_checked = Signal(int, bool, str)
    preview_ready = Signal(object, str)  # CloudPreview or None, error text
    consent_checked = Signal(int, bool)  # generation, would this request go to the cloud unasked


class _SearchJob(QRunnable):
    def __init__(
        self,
        generation: int,
        query: str,
        project: str | None,
        service: SearchService,
        signals: _Signals,
        *,
        quick: bool = False,
    ) -> None:
        super().__init__()
        self._args = (generation, query, project, service, signals)
        self._quick = quick

    def run(self) -> None:
        generation, query, project, service, signals = self._args
        if self._quick:
            signals.quick_done.emit(generation, service.search_quick(query, project))
        else:
            signals.done.emit(generation, service.search(query, project))


class _WarmJob(QRunnable):
    def __init__(self, service: SearchService) -> None:
        super().__init__()
        self._service = service

    def run(self) -> None:
        try:
            self._service.warm()
        except Exception:  # noqa: BLE001  # warm-up is an optimisation only
            return


class _StreamJob(QRunnable):
    """Runs an assistant generator off the UI thread, forwarding each event.

    ``cancel`` stops it at the next event and closes the generator, which closes the HTTP stream so
    the model stops generating; ``finished`` lets a caller wait before unloading the model.
    """

    def __init__(self, generation: int, events: Iterator[Event], signals: _Signals) -> None:
        super().__init__()
        self._generation = generation
        self._events = events
        self._signals = signals
        self._cancelled = threading.Event()
        self.finished = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def run(self) -> None:
        try:
            for event in self._events:
                if self._cancelled.is_set():
                    break
                self._signals.streamed.emit(self._generation, event)
        except Exception as exc:  # noqa: BLE001  # unexpected: show it rather than die silently in the pool
            self._signals.streamed.emit(self._generation, Failed(f"{type(exc).__name__}: {exc}"))
        finally:
            close = getattr(self._events, "close", None)
            if callable(close):
                close()
            self.finished.set()


class _CloudProbeJob(QRunnable):
    """Asks whether a cloud provider is configured; building the context is not UI-thread work."""

    def __init__(self, token: int, assistant: AssistantService, signals: _Signals) -> None:
        super().__init__()
        self._token, self._assistant, self._signals = token, assistant, signals

    def run(self) -> None:
        destination = ""
        try:
            available = self._assistant.cloud_available()
            if available:
                destination = self._assistant.cloud_destination() or ""
        except Exception:  # noqa: BLE001  # no index yet, say: the button is optional
            available = False
        self._signals.cloud_checked.emit(self._token, available, destination)


class _ConsentJob(QRunnable):
    """Asks whether the user's routing sends this request to the cloud without their consent."""

    def __init__(self, generation: int, assistant: AssistantService, signals: _Signals) -> None:
        super().__init__()
        self._generation, self._assistant, self._signals = generation, assistant, signals

    def run(self) -> None:
        try:
            needs = self._assistant.needs_cloud_consent()
        except Exception:  # noqa: BLE001  # the request itself will report the real problem
            needs = False
        self._signals.consent_checked.emit(self._generation, needs)


class _PreviewJob(QRunnable):
    """Builds the "what will be sent" preview (retrieval and masking) off the UI thread."""

    def __init__(self, build: Callable[[], object], signals: _Signals) -> None:
        super().__init__()
        self._build, self._signals = build, signals

    def run(self) -> None:
        try:
            self._signals.preview_ready.emit(self._build(), "")
        except Exception as exc:  # noqa: BLE001  # e.g. a private pinned file: shown, not raised
            self._signals.preview_ready.emit(None, str(exc))


class _CallJob(QRunnable):
    """Runs a blocking call (model load/unload) in the background and reports a status line."""

    def __init__(self, signals: _Signals, call: object, ok: str) -> None:
        super().__init__()
        self._signals, self._call, self._ok = signals, call, ok

    def run(self) -> None:
        try:
            result = self._call()  # type: ignore[operator]
            self._signals.status.emit(str(result) if result else self._ok)
        except Exception as exc:  # noqa: BLE001  # report, never crash the pool thread
            self._signals.status.emit(f"{type(exc).__name__}: {exc}")
