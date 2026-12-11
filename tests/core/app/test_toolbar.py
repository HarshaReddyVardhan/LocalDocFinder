"""The toolbar above the answer: real buttons, a way back to Search, Esc, readable status."""

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPushButton
from tests.core.app.test_app import FakeService, result
from tests.core.app.test_modes import FakeAssistant, wait_for
from tests.core.app.test_window_documents import OpeningLauncher

from localdoc_finder.entrypoints.app.popup_parts import TOOLBAR_BUTTON_HEIGHT
from localdoc_finder.entrypoints.app.theme import Scheme, popup_style
from localdoc_finder.entrypoints.app.window import Mode, SearchWindow


@pytest.fixture
def parts(qapp: QApplication, tmp_path: Path) -> tuple[SearchWindow, FakeAssistant]:
    assistant = FakeAssistant()
    window = SearchWindow(
        FakeService([result(path=r"D:\p\a.py")]),  # type: ignore[arg-type]
        OpeningLauncher(),
        tmp_path,
        assistant,  # type: ignore[arg-type]
    )
    window.show()
    return window, assistant


def test_the_toolbar_shows_outside_search_only(parts: tuple[SearchWindow, FakeAssistant]) -> None:
    window, _ = parts
    assert not window.toolbar.isVisible()
    window.set_mode(Mode.CHAT)
    assert window.toolbar.isVisible() and window.back_button.isVisible()
    window.set_mode(Mode.SEARCH)
    assert not window.toolbar.isVisible()


def test_recent_sits_beside_the_search_box_not_in_the_dock(
    parts: tuple[SearchWindow, FakeAssistant],
) -> None:
    window, _ = parts
    assert window.recent_button.isVisible()
    assert window.recent_button.parent() is not window.status.parent()
    window.set_mode(Mode.CHAT)
    assert not window.recent_button.isVisible()


def test_the_conversation_buttons_are_real_buttons(
    parts: tuple[SearchWindow, FakeAssistant],
) -> None:
    window, _ = parts
    window.set_mode(Mode.CHAT)
    buttons = [window.back_button, window.new_chat_button, window.history_button]
    for button in buttons:
        assert button.objectName() == "toolbarButton"
        assert button.minimumHeight() >= TOOLBAR_BUTTON_HEIGHT
        assert button.focusPolicy() & Qt.FocusPolicy.TabFocus
        assert button.toolTip()
    assert window.toolbar.isAncestorOf(window.new_chat_button)
    assert not window.toolbar.isAncestorOf(window.status)  # the dock keeps the status


def test_back_button_returns_to_search_and_keeps_the_conversation(
    parts: tuple[SearchWindow, FakeAssistant],
) -> None:
    window, _ = parts
    window.set_mode(Mode.CHAT)
    window._transcript.begin_turn("hello").answer = "hi"
    window.back_button.click()
    assert window._mode is Mode.SEARCH
    assert window.mode_bar.current_title() == "Search"
    window.set_mode(Mode.CHAT)
    assert window._transcript  # still there


def test_esc_goes_back_to_search_from_chat_and_closes_from_search(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant]
) -> None:
    window, _ = parts
    window.set_mode(Mode.CHAT)
    window._on_escape()  # what the Esc shortcut calls
    assert window._mode is Mode.SEARCH and window.isVisible()
    window._on_escape()
    assert not window.isVisible()  # in Search, Esc still closes


def test_the_status_and_hints_are_readable(qapp: QApplication) -> None:
    style = popup_style(Scheme.LIGHT)
    rule = style[style.index("QLabel#status") :].split("}")[0]
    assert "font-size:13px" in rule.replace(" ", "")


def test_a_cloud_chat_says_ready_instead_of_loading_a_model(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant]
) -> None:
    window, assistant = parts
    assistant.answers_in_cloud = lambda: True  # type: ignore[method-assign]
    window.set_mode(Mode.CHAT)
    wait_for(qapp, lambda: window.status.text() == "Ready")
    assert ("begin", None) not in assistant.calls


def test_a_local_chat_still_says_the_model_is_loading(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant]
) -> None:
    window, assistant = parts
    window.set_mode(Mode.CHAT)
    wait_for(qapp, lambda: ("begin", None) in assistant.calls)
    wait_for(qapp, lambda: window.status.text() == "chat model ready")


def test_toolbar_buttons_are_all_push_buttons(parts: tuple[SearchWindow, FakeAssistant]) -> None:
    window, _ = parts
    for name in (
        "back_button",
        "new_chat_button",
        "history_button",
        "model_button",
        "cloud_button",
    ):
        assert isinstance(getattr(window, name), QPushButton)
