"""The Chat | Sources (N) tabs: files accumulate over the conversation, drawn like Search."""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from tests.core.app.test_app import FakeService, result
from tests.core.app.test_chat_continuity import ask
from tests.core.app.test_modes import FakeAssistant, source
from tests.core.app.test_window_documents import OpeningLauncher

from localdoc_finder.entrypoints.app.assistant import Delta, Finished
from localdoc_finder.entrypoints.app.chat_log import ChatTranscript, merge_sources
from localdoc_finder.entrypoints.app.sources_panel import SourcesView, source_row
from localdoc_finder.entrypoints.app.window import Mode, SearchWindow


def test_merge_keeps_one_entry_per_path_newest_first() -> None:
    newest = [source(1, r"D:\p\b.py"), source(2, r"D:\p\A.py")]
    older = [source(1, r"D:\p\a.py"), source(2, r"D:\p\c.py")]
    merged = merge_sources([newest, older])
    assert [s.path for s in merged] == [r"D:\p\b.py", r"D:\p\A.py", r"D:\p\c.py"]
    assert merged[1] is newest[1]  # a file cited again keeps its newest citation (case ignored)


def test_the_transcript_lists_every_turns_files_and_forgets_on_clear() -> None:
    log = ChatTranscript()
    log.begin_turn("one").sources = [source(1, r"D:\p\a.py")]
    log.begin_turn("two").sources = [source(1, r"D:\p\b.py"), source(2, r"D:\p\a.py")]
    assert [s.path for s in log.all_sources()] == [r"D:\p\b.py", r"D:\p\a.py"]
    log.clear()
    assert log.all_sources() == []


def test_a_row_shows_the_location_and_the_passage() -> None:
    row = source_row(source(1, r"D:\p\a.py", line=7))
    assert (row.name, row.detail) == ("a.py", "lines 7-10")
    assert row.snippet == "body"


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


def test_the_tabs_show_in_chat_with_the_file_count(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, _, _ = parts
    assert not window.tabs.isVisible()
    window.set_mode(Mode.CHAT)
    assert window.tabs.isVisible() and window.tabs.current_title() == "Chat"
    ask(qapp, window, "what?", 1)
    window._choose_tab("sources")
    assert window.tabs.current_title() == "Sources (2)"
    assert window._answer_column.currentWidget() is window.sources
    window._choose_tab("answer")
    assert window._answer_column.currentWidget() is window.answer


def test_a_new_question_returns_to_the_answer_and_keeps_the_files(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, assistant, _ = parts
    window.set_mode(Mode.CHAT)
    ask(qapp, window, "first", 1)
    window._choose_tab("sources")
    assistant.events = [Delta("more [1]"), Finished([source(1, r"D:\p\c.py", 3)])]
    window.status.setText("")
    ask(qapp, window, "second", 2)
    assert window._answer_column.currentWidget() is window.answer
    assert window.sources.count() == 3  # c.py joined a.py and b.py


def test_new_chat_clears_the_files(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, _, _ = parts
    window.set_mode(Mode.CHAT)
    ask(qapp, window, "what?", 1)
    window._choose_tab("sources")
    window.new_chat()
    assert window.sources.count() == 0
    assert window._answer_column.currentWidget() is window._empty_chat


def test_leaving_chat_hides_the_tabs_and_comes_back_on_the_answer(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, _, _ = parts
    window.set_mode(Mode.CHAT)
    window._choose_tab("sources")
    window.set_mode(Mode.SEARCH)
    assert not window.tabs.isVisible()
    window.set_mode(Mode.CHAT)
    assert window._answer_column.currentWidget() is window._empty_chat  # nothing asked yet


def test_enter_opens_the_highlighted_file(
    qapp: QApplication, parts: tuple[SearchWindow, FakeAssistant, OpeningLauncher]
) -> None:
    window, _, launcher = parts
    window.set_mode(Mode.CHAT)
    window.sources.set_sources([source(1, r"D:\p\a.py", 7)])
    window.sources.itemActivated.emit(window.sources.item(0))
    assert launcher.opened == [("editor", r"D:\p\a.py", 7)]


def test_the_context_menu_offers_the_four_actions(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done: list[str] = []
    view = SourcesView(
        tmp_path,
        on_open=lambda s: done.append(f"open {s.path}"),
        on_copy_path=lambda s: done.append("path"),
        on_show=lambda s: done.append("show"),
        on_copy_name=lambda s: done.append("name"),
    )
    view.set_sources([source(1, r"D:\p\a.py")])
    view.setCurrentRow(0)
    for label, expected in (("Copy file name", "name"), ("Show in folder", "show")):
        view._run(label)
        assert done[-1] == expected
