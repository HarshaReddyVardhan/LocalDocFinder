"""The workspace layout: sidebar of modes, inspector, empty states and ordinary-window manners."""

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from tests.core.app.test_app import FakeService, result
from tests.core.app.test_modes import FakeAssistant, wait_for

from localdoc_finder.entrypoints.app.controller import Launcher
from localdoc_finder.entrypoints.app.theme import Scheme
from localdoc_finder.entrypoints.app.window import Mode
from localdoc_finder.entrypoints.app.workspace_parts import NO_SELECTION, KeyButton, SideNav
from localdoc_finder.entrypoints.app.workspace_theme import workspace_style
from localdoc_finder.entrypoints.app.workspace_window import (
    EMPTY_NONE,
    EMPTY_START,
    WorkspaceWindow,
)

Parts = tuple[WorkspaceWindow, FakeService, list[object]]


@pytest.fixture
def parts(qapp: QApplication, tmp_path: Path) -> Parts:
    service = FakeService([result(path=r"D:\p\a.py"), result(path=r"D:\p\b.py", symbol="g")])
    calls: list[object] = []
    launcher = Launcher(
        startfile=lambda p: calls.append(("open", p)),
        popen=lambda cmd, **kw: calls.append(("run", cmd)),
        which=lambda _n: "code",
    )
    window = WorkspaceWindow(
        service,  # type: ignore[arg-type]
        launcher,
        tmp_path / "thumbs",
        FakeAssistant(),  # type: ignore[arg-type]
    )
    return window, service, calls


def search(qapp: QApplication, window: WorkspaceWindow, text: str = "query") -> None:
    window.show()
    QTest.keyClicks(window.input, text)
    wait_for(qapp, lambda: window.list.count() > 0 or not window._full_pending)


def test_it_is_an_ordinary_framed_window(parts: Parts) -> None:
    window, _, _ = parts
    flags = window.windowFlags()
    assert not flags & Qt.WindowType.FramelessWindowHint
    assert not flags & Qt.WindowType.WindowStaysOnTopHint
    assert not window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    window.set_docked(False)  # the popup's launcher state does not exist here
    assert window.windowFlags() == flags


def test_the_sidebar_lists_the_modes_with_their_keys(parts: Parts) -> None:
    window, _, _ = parts
    nav = window.mode_bar
    assert isinstance(nav, SideNav)
    assert nav.values() == ["search", "chat"]
    assert nav.current_title() == "Search"
    caps = [item.cap.text() for item in nav.findChildren(KeyButton)]
    assert caps == ["Ctrl+1", "Ctrl+2"]


def test_ctrl_number_switches_mode_and_ctrl_k_returns_to_search(
    qapp: QApplication, parts: Parts
) -> None:
    window, _, _ = parts
    window.show()
    window.choose_mode_at(1)
    assert window.mode is Mode.CHAT
    assert window.mode_bar.current_title() == "Chat"
    window.choose_mode_at(7)  # no eighth mode: nothing happens
    assert window.mode is Mode.CHAT
    window.focus_search()
    assert window.mode is Mode.SEARCH


def test_the_empty_states_guide_start_and_no_match(qapp: QApplication, parts: Parts) -> None:
    window, service, _ = parts
    window.show()
    assert window.empty_state.isVisible()
    assert window.empty_state.text() == EMPTY_START
    service.results = []
    search(qapp, window, "nothing here")
    wait_for(qapp, lambda: window.empty_state.text() == EMPTY_NONE.format(query="nothing here"))
    assert window.empty_state.text() == EMPTY_NONE.format(query="nothing here")


def test_the_inspector_shows_the_selected_result(qapp: QApplication, parts: Parts) -> None:
    window, _, _ = parts
    assert window.inspector.empty.text() == NO_SELECTION
    search(qapp, window)
    wait_for(qapp, window.inspector.details.isVisible)
    assert not window.empty_state.isVisible()
    assert window.inspector.name.text() == "a.py"
    assert not window.inspector.value("Where").startswith("·")
    window.list.setCurrentRow(1)
    assert window.inspector.name.text() == "b.py"


def test_ctrl_i_hides_the_inspector_and_other_modes_give_it_up(
    qapp: QApplication, parts: Parts
) -> None:
    window, _, _ = parts
    window.show()
    assert window.inspector.isVisible()
    window.toggle_inspector()
    assert not window.inspector.isVisible()
    window.toggle_inspector()
    window.set_mode(Mode.CHAT)
    assert not window.inspector.isVisible()  # the answer needs the room


def test_opening_a_file_keeps_the_window_open(qapp: QApplication, parts: Parts) -> None:
    window, _, calls = parts
    search(qapp, window)
    wait_for(qapp, lambda: window.selected() is not None)
    window.inspector.buttons[0].click()  # Open
    assert calls and calls[0][0] == "open"  # type: ignore[index]
    assert window.isVisible()


def test_esc_clears_the_query_before_hiding(qapp: QApplication, parts: Parts) -> None:
    window, _, _ = parts
    search(qapp, window)
    window._on_escape()
    assert window.input.text() == ""
    assert window.isVisible()
    window._on_escape()
    assert not window.isVisible()


def test_the_close_button_hides_to_the_tray(parts: Parts) -> None:
    window, _, _ = parts
    window.show()
    event = QCloseEvent()
    window.closeEvent(event)
    assert not event.isAccepted()
    assert not window.isVisible()


def test_it_stays_open_when_it_loses_the_focus(parts: Parts) -> None:
    window, _, _ = parts
    window.show()
    window._hide_if_inactive()
    assert window.isVisible()


def test_settings_opens_without_hiding(parts: Parts) -> None:
    window, _, _ = parts
    window.show()
    asked: list[bool] = []
    window.settings_requested.connect(lambda: asked.append(True))
    window.settings_button.click()
    assert asked == [True]
    assert window.isVisible()


def test_summon_centres_once_then_keeps_the_users_place(parts: Parts) -> None:
    window, _, _ = parts
    window.summon()
    window.move(window.x() + 40, window.y() + 30)
    moved = window.pos()
    window.dismiss()
    window.summon()
    assert window.pos() == moved


@pytest.mark.parametrize("scheme", [Scheme.LIGHT, Scheme.DARK])
def test_it_restyles_in_both_schemes(parts: Parts, scheme: Scheme) -> None:
    window, _, _ = parts
    window.apply_scheme(scheme)
    assert window.styleSheet() == workspace_style(scheme)
    window.show()
    window.grab()  # paints without the card's shadow code
