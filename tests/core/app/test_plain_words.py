"""Plain words in the app: the empty chat, the consent buttons, the Compare steps."""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from tests.core.app.test_app import FakeService, result
from tests.core.app.test_modes import FakeAssistant, wait_for
from tests.core.app.test_window_documents import OpeningLauncher

from localdoc_finder.entrypoints.app.compare_panel import DROP_HINT
from localdoc_finder.entrypoints.app.modes import CHAT_EXAMPLES, CHAT_INTRO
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


def test_an_empty_chat_says_what_to_do_and_offers_three_questions(
    parts: tuple[SearchWindow, FakeAssistant],
) -> None:
    window, _ = parts
    window.set_mode(Mode.CHAT)
    assert window._answer_column.currentWidget() is window._empty_chat
    assert CHAT_INTRO == "Ask anything about your files. Drop a file here to talk about it."
    assert [b.text() for b in window.example_buttons] == list(CHAT_EXAMPLES)
    assert len(CHAT_EXAMPLES) == 3


def test_clicking_an_example_asks_it(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant]
) -> None:
    window, assistant = parts
    window.set_mode(Mode.CHAT)
    wait_for(qapp, lambda: ("begin", None) in assistant.calls)
    window.example_buttons[0].click()
    wait_for(qapp, lambda: any(kind == "chat" for kind, _ in assistant.calls))
    assert window._answer_column.currentWidget() is window.answer  # the examples go away
    assert CHAT_EXAMPLES[0] in window.answer.toPlainText()


def test_the_empty_compare_list_shows_the_three_steps() -> None:
    steps = DROP_HINT.splitlines()
    assert steps[:3] == ["1  Add files", "2  Say what you want", "3  Compare"]
