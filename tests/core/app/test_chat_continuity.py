"""Chat keeps its conversation, each mode keeps its own work, sources and toasts behave."""

from pathlib import Path

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication, QShortcut
from PySide6.QtWidgets import QApplication, QWidget
from tests.core.app.test_app import FakeService, result
from tests.core.app.test_modes import FakeAssistant, source, wait_for
from tests.core.app.test_window_documents import OpeningLauncher

from localdoc_finder.entrypoints.app.assistant import Delta, Finished, Step
from localdoc_finder.entrypoints.app.chat_log import (
    ChatTranscript,
    ModeMemory,
    elapsed_text,
    parse_citation,
    source_title,
)
from localdoc_finder.entrypoints.app.result_delegate import ROW_ROLE, ResultDelegate
from localdoc_finder.entrypoints.app.result_layout import folder_hint
from localdoc_finder.entrypoints.app.theme import TOKENS, Scheme
from localdoc_finder.entrypoints.app.toast import Toast, show_toast, toast_style
from localdoc_finder.entrypoints.app.window import Mode, SearchWindow


def test_folder_hint_keeps_the_last_two_folders() -> None:
    assert folder_hint(r"D:\Uni\Data Mining\PDFS\a.pdf", last=2) == "Data Mining \u203a PDFS"
    assert folder_hint(r"D:\a.pdf", last=2) == "D:"


def test_elapsed_text_names_the_step_and_the_seconds() -> None:
    assert elapsed_text("searching your files…", 4, 0).endswith("searching your files… 4s")
    assert elapsed_text("x", -3).endswith("x 0s")


def test_source_title_has_name_and_location() -> None:
    assert source_title(source(1)) == "[1] a.py (lines 7-10)"


def test_mode_memory_keeps_each_modes_text() -> None:
    memory = ModeMemory()
    memory.save("search", "invoice")
    memory.save("chat", "why?")
    assert (memory.recall("search"), memory.recall("chat"), memory.recall("compare")) == (
        "invoice",
        "why?",
        "",
    )


def test_citations_resolve_per_turn() -> None:
    log = ChatTranscript()
    log.begin_turn("one").answer = "see [1]"
    log.current.sources = [source(1, r"D:\old.py")]
    log.begin_turn("two").answer = "see [1]"
    log.current.sources = [source(1, r"D:\new.py")]
    text = log.markdown()
    assert "(cite:0.1)" in text and "(cite:1)" in text and "---" in text
    old, new = parse_citation("0.1"), parse_citation("1")
    assert old == (0, 1) and new == (None, 1)
    assert log.source_for(0, 1).path.endswith("old.py")  # type: ignore[union-attr]
    assert log.source_for(None, 1).path.endswith("new.py")  # type: ignore[union-attr]
    assert log.source_for(5, 1) is None and parse_citation("x") is None


@pytest.fixture
def parts(
    qapp: QApplication, tmp_path: Path
) -> tuple[SearchWindow, FakeAssistant, OpeningLauncher]:
    launcher = OpeningLauncher()
    assistant = FakeAssistant()
    window = SearchWindow(
        FakeService([result(path=r"D:\p\a.py")]),  # type: ignore[arg-type]
        launcher,
        tmp_path,
        assistant,  # type: ignore[arg-type]
    )
    window.show()
    return window, assistant, launcher


def ask(qapp: QApplication, window: SearchWindow, text: str, done: int) -> None:
    window.input.setText(text)
    window.submit()
    wait_for(
        qapp,
        lambda: (
            len(window._transcript.latest_sources()) > 0 and window.status.text().startswith("done")
        ),
    )
    assert len(window._transcript.turns) == done


def test_a_follow_up_keeps_the_earlier_turn_and_its_citations(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, assistant, launcher = parts
    window.set_mode(Mode.CHAT)
    ask(qapp, window, "first question", 1)
    assert window.input.placeholderText() == "Ask a follow-up…"
    assistant.events = [Delta("later [1]"), Finished([source(1, r"D:\p\c.py", 3)])]
    window.status.setText("")
    ask(qapp, window, "second question", 2)
    text = window.answer.toPlainText()
    assert "first question" in text and "second question" in text
    # The files of both turns are listed, the newest answer's first.
    assert [s.path for s in window.sources.sources] == [r"D:\p\c.py", r"D:\p\a.py", r"D:\p\b.py"]
    window.answer.anchorClicked.emit(QUrl("cite:0.2"))  # an older turn's own source
    assert window.sources.current_source().path == r"D:\p\b.py"  # type: ignore[union-attr]
    window.answer.anchorClicked.emit(QUrl("cite:1"))
    assert window.sources.current_source().path == r"D:\p\c.py"  # type: ignore[union-attr]
    assert window.tabs.current_title().startswith("Sources")  # the click switched tabs
    assert launcher.opened == []  # selecting is not opening
    window.new_chat()
    assert window.sources.count() == 0
    assert window.answer.toPlainText() == "" and not window._transcript
    assert window.input.placeholderText() != "Ask a follow-up…"
    assert window._chat.session_id is None


def test_new_chat_button_is_only_in_chat(
    parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher],
) -> None:
    window, _, _ = parts
    assert not window.new_chat_button.isVisible()
    window.set_mode(Mode.CHAT)
    assert window.new_chat_button.isVisible()
    window.set_mode(Mode.SEARCH)
    assert not window.new_chat_button.isVisible()


def test_modes_keep_their_text_chat_and_results(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, assistant, _ = parts
    window.input.setText("invoice")
    window.run_search()
    wait_for(qapp, lambda: bool(window._found))
    window.set_mode(Mode.CHAT)
    assert window.input.text() == ""
    ask(qapp, window, "what?", 1)
    window.input.setText("draft follow-up")
    window.set_mode(Mode.SEARCH)
    wait_for(qapp, lambda: ("end", "left chat mode") in assistant.calls)
    assert window.input.text() == "invoice" and window.list.count() > 0
    window.set_mode(Mode.CHAT)
    assert window.input.text() == "draft follow-up"
    assert "what?" in window.answer.toPlainText()
    assert window._chat.session_id == 42  # the session survived the model being freed
    assert window.sources_list.count() == 2


def test_steps_show_a_counter_until_the_first_token(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, _, _ = parts
    window.set_mode(Mode.CHAT)
    window._on_event(window._generation, Step("Picking the best of 5 matches…"))
    assert "Picking the best of 5 matches… 0s" in window.status.text()
    assert window._progress.isActive()
    window._on_event(window._generation, Delta("hi"))
    assert not window._progress.isActive()
    assert window.status.text() == "Writing…"  # the first word replaces the step


def test_source_rows_are_drawn_like_search_results_with_the_same_actions(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, _, launcher = parts
    revealed: list[str] = []
    launcher.reveal_path = revealed.append  # type: ignore[method-assign]
    window.set_mode(Mode.CHAT)
    window.sources.set_sources([source(1, r"D:\Uni\Data Mining\PDFS\a.pdf")])
    assert isinstance(window.sources.itemDelegate(), ResultDelegate)  # no second row renderer
    row = window.sources.item(0).data(ROW_ROLE)
    assert (row.name, row.path) == ("a.pdf", r"D:\Uni\Data Mining\PDFS\a.pdf")
    window.sources.setCurrentRow(0)
    keys = {sc.key().toString(): sc for sc in window.sources.findChildren(QShortcut)}
    keys["Ctrl+C"].activated.emit()  # copy the path, as in Search
    assert QGuiApplication.clipboard().text().endswith("a.pdf")
    assert window._card.findChild(Toast) is not None
    keys["Ctrl+Return"].activated.emit()  # show in its folder
    assert revealed == [r"D:\Uni\Data Mining\PDFS\a.pdf"]


def test_a_new_toast_replaces_the_old_and_never_takes_focus(qapp: QApplication) -> None:
    host = QWidget()
    host.resize(400, 300)
    host.show()
    first = show_toast(host, "one")
    second = show_toast(host, "two", "error")
    assert first.isHidden() and second.isVisible()
    assert second.focusPolicy().name == "NoFocus" and not second.hasFocus()
    assert second.y() > host.height() // 2
    assert toast_style("info", Scheme.LIGHT) != toast_style("info", Scheme.DARK)
    assert TOKENS[Scheme.DARK].danger in toast_style("error", Scheme.DARK)
