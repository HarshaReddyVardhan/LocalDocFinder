"""The popup shows keyword matches at once when the full search is slow, then replaces them."""

import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from tests.core.app.test_app import FakeService, result, wait_for

from localdoc_finder.application.skills.search import SearchResult
from localdoc_finder.entrypoints.app import window as window_mod
from localdoc_finder.entrypoints.app.controller import Launcher, SearchOutcome
from localdoc_finder.entrypoints.app.window import SearchWindow

KEYWORD = [result(path=r"D:\p\kw1.py"), result(path=r"D:\p\kw2.py")]
FULL = [result(path=r"D:\p\kw2.py"), result(path=r"D:\p\full.py"), result(path=r"D:\p\kw1.py")]


class GatedService(FakeService):
    """A full search that waits for the test to let it go: a slow (cloud) query embedding."""

    def __init__(self) -> None:
        super().__init__(FULL)
        self.gate = threading.Event()
        self.gate.set()  # open unless a test closes it
        self.quick_results: list[SearchResult] = KEYWORD

    def search(self, query: str, project: str | None) -> SearchOutcome:
        self.gate.wait(10)
        return super().search(query, project)

    def search_quick(self, query: str, project: str | None) -> SearchOutcome:
        return SearchOutcome(self.quick_results, 2.0)


@pytest.fixture
def two_stage(qapp: QApplication, tmp_path: Path) -> tuple[SearchWindow, GatedService]:
    service = GatedService()
    win = SearchWindow(service, Launcher(), tmp_path / "thumbs")  # type: ignore[arg-type]
    return win, service


def names(win: SearchWindow) -> list[str]:
    return [Path(r.path).name for r in win._results]


def start_search(win: SearchWindow, text: str) -> None:
    """What the debounce timer does, now."""
    win.input.blockSignals(True)
    win.input.setText(text)
    win.input.blockSignals(False)
    win.run_search()


def settle(qapp: QApplication, seconds: float = 0.4) -> None:
    wait_for(qapp, lambda: False, timeout=seconds)  # let queued signals and timers run


def test_a_fast_full_search_never_shows_the_keyword_page(
    qapp: QApplication,
    two_stage: tuple[SearchWindow, GatedService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, _ = two_stage
    monkeypatch.setattr(window_mod, "FIRST_PAINT_MS", 300)
    shown: list[list[str]] = []
    original = win.show_results

    def spy(outcome: SearchOutcome, **kw: bool) -> None:
        original(outcome, **kw)
        shown.append(names(win))

    win.show_results = spy  # type: ignore[method-assign]
    start_search(win, "x")
    wait_for(qapp, lambda: bool(shown))
    settle(qapp, 0.5)  # past the first-paint deadline: the keyword page must stay dropped
    assert shown == [["kw2.py", "full.py", "kw1.py"]]
    assert "refining" not in win.status.text()


def test_a_slow_full_search_shows_keyword_matches_then_replaces_them(
    qapp: QApplication,
    two_stage: tuple[SearchWindow, GatedService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, service = two_stage
    monkeypatch.setattr(window_mod, "FIRST_PAINT_MS", 20)
    service.gate.clear()
    start_search(win, "x")
    wait_for(qapp, lambda: names(win) == ["kw1.py", "kw2.py"])
    assert names(win) == ["kw1.py", "kw2.py"]
    assert "refining" in win.status.text()  # the quiet hint while stage 2 is pending
    service.gate.set()
    wait_for(qapp, lambda: len(win._results) == 3)
    assert names(win) == ["kw2.py", "full.py", "kw1.py"]
    assert "refining" not in win.status.text()
    assert win.status.text() == "3 results in 12 ms"


def test_the_selected_file_stays_selected_when_the_full_results_arrive(
    qapp: QApplication,
    two_stage: tuple[SearchWindow, GatedService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, service = two_stage
    monkeypatch.setattr(window_mod, "FIRST_PAINT_MS", 20)
    service.gate.clear()
    start_search(win, "x")
    wait_for(qapp, lambda: names(win) == ["kw1.py", "kw2.py"])
    win.list.setCurrentRow(1)  # kw2.py, which sits at row 0 in the full list
    service.gate.set()
    wait_for(qapp, lambda: len(win._results) == 3)
    assert win.selected() is not None
    assert Path(win.selected().path).name == "kw2.py"  # type: ignore[union-attr]
    assert win.list.currentRow() == 0


def test_selection_falls_back_to_the_top_when_its_file_is_gone(
    qapp: QApplication,
    two_stage: tuple[SearchWindow, GatedService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, service = two_stage
    monkeypatch.setattr(window_mod, "FIRST_PAINT_MS", 20)
    service.quick_results = [result(path=r"D:\p\only_kw.py"), *KEYWORD]
    service.gate.clear()
    start_search(win, "x")
    wait_for(qapp, lambda: len(win._results) == 3)
    win.list.setCurrentRow(0)  # only_kw.py, absent from the full results
    service.gate.set()
    wait_for(qapp, lambda: "refining" not in win.status.text() and len(win._results) == 3)
    assert win.list.currentRow() == 0


def test_results_for_an_older_query_are_dropped(
    qapp: QApplication, two_stage: tuple[SearchWindow, GatedService]
) -> None:
    win, _ = two_stage
    win._generation = 7
    win._full_pending = True
    win._on_quick_outcome(6, SearchOutcome(KEYWORD, 1.0))  # the user typed more since
    win._on_outcome(6, SearchOutcome(FULL, 1.0))
    assert win.list.count() == 0
    win._on_quick_outcome(7, SearchOutcome(KEYWORD, 1.0))
    win._paint_quick()
    assert names(win) == ["kw1.py", "kw2.py"]


def test_the_keyword_page_of_an_older_query_does_not_overwrite_a_newer_one(
    qapp: QApplication,
    two_stage: tuple[SearchWindow, GatedService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, service = two_stage
    monkeypatch.setattr(window_mod, "FIRST_PAINT_MS", 20)
    service.gate.clear()
    start_search(win, "first")
    generation = win._generation
    start_search(win, "second")  # supersedes the first before anything came back
    assert win._generation == generation + 1
    win._on_outcome(generation, SearchOutcome([result(path=r"D:\p\stale.py")], 1.0))
    win._on_quick_outcome(generation, SearchOutcome([result(path=r"D:\p\stale.py")], 1.0))
    assert "stale.py" not in names(win)
    service.gate.set()
    wait_for(qapp, lambda: len(win._results) == 3)
    assert "stale.py" not in names(win)


def test_an_empty_keyword_page_is_not_painted(
    qapp: QApplication,
    two_stage: tuple[SearchWindow, GatedService],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    win, service = two_stage
    monkeypatch.setattr(window_mod, "FIRST_PAINT_MS", 20)
    service.quick_results = []
    service.gate.clear()
    start_search(win, "x")
    settle(qapp, 0.3)
    assert win.list.count() == 0
    assert win.status.text() != "No results."  # the full search has not spoken yet
    service.gate.set()
    wait_for(qapp, lambda: len(win._results) == 3)
