import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, cast

import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QApplication
from tests.core.app.test_app import FakeService
from tests.core.app.test_modes import FakeAssistant
from tests.core.conftest import Chat, CloudRig, Env

from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.settings import PrivacySettings
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.application.skills.compare import (
    Citation,
    CompareInput,
    CompareRun,
    CompareSource,
    SourceInfo,
)
from localdoc_finder.entrypoints.app.assistant import (
    AssistantService,
    CloudPreview,
    CompareDone,
    CompareReview,
    Delta,
    Event,
    PreparedCompare,
    Step,
)
from localdoc_finder.entrypoints.app.cloud_dialog import CloudAnswer
from localdoc_finder.entrypoints.app.compare_controller import STARTER_PROMPTS, CompareController
from localdoc_finder.entrypoints.app.compare_panel import ComparePanel
from localdoc_finder.entrypoints.app.controller import Launcher
from localdoc_finder.entrypoints.app.window import Mode, SearchWindow

OFFER_A = "Offer A: salary 90000 EUR, 25 days holiday."
OFFER_B = "Offer B: salary 85000 EUR, 30 days holiday."


def wait_for(qapp: QApplication, condition: Callable[[], bool], timeout: float = 8.0) -> None:
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)


def write(env: Env, rel: str, text: str) -> str:
    path = env.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


@dataclass
class Dialogs:
    """The file dialog, path box and paste dialog, answered from the test."""

    files: list[str] = field(default_factory=list)
    path: str | None = None
    text: tuple[str, str] | None = None
    consent: CloudAnswer = field(default_factory=lambda: CloudAnswer(True))
    previews: list[CloudPreview] = field(default_factory=list)
    opened: list[str] = field(default_factory=list)

    def confirm(self, preview: CloudPreview) -> CloudAnswer:
        self.previews.append(preview)
        return self.consent


def make_panel(controller: CompareController, dialogs: Dialogs) -> ComparePanel:
    return ComparePanel(
        controller,
        pick_files=lambda: dialogs.files,
        ask_for_path=lambda: dialogs.path,
        ask_for_text=lambda: dialogs.text,
        open_path=dialogs.opened.append,
        confirm_cloud=dialogs.confirm,
    )


@pytest.fixture
def dialogs() -> Dialogs:
    return Dialogs()


@pytest.fixture
def stack(
    qapp: QApplication, skill_ctx: SkillContext, chat: Chat, dialogs: Dialogs
) -> tuple[ComparePanel, CompareController]:
    controller = CompareController(AssistantService(lambda: skill_ctx))
    return make_panel(controller, dialogs), controller


def rows_text(panel: ComparePanel) -> list[str]:
    return [panel.documents.item(i).text() for i in range(panel.documents.count())]


def finished(panel: ComparePanel) -> bool:
    return not panel._busy


def drop(target: object, paths: list[Path | str]) -> None:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    event = QDropEvent(
        QPointF(5, 5),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    target.dropEvent(event)  # type: ignore[attr-defined]


class TestInstruction:
    def test_every_chip_fills_the_box(self, stack: tuple[ComparePanel, CompareController]) -> None:
        panel, controller = stack
        assert len(panel.chips) == len(STARTER_PROMPTS)
        for chip, (label, text) in zip(panel.chips, STARTER_PROMPTS, strict=True):
            assert chip.text() == label
            panel.instruction.clear()
            chip.click()
            assert panel.instruction.toPlainText() == text
            assert controller.instruction == text

    def test_the_blank_of_a_starter_is_selected_ready_to_type_over(
        self, stack: tuple[ComparePanel, CompareController]
    ) -> None:
        panel, _ = stack
        panel.chips[1].click()
        assert panel.instruction.textCursor().selectedText() == "…"

    def test_typing_updates_the_controller(
        self, stack: tuple[ComparePanel, CompareController]
    ) -> None:
        panel, controller = stack
        panel.instruction.setPlainText("List the differences")
        assert controller.instruction == "List the differences"


class TestDocuments:
    def test_add_files_dialog_adds_every_picked_file(
        self, stack: tuple[ComparePanel, CompareController], dialogs: Dialogs, env: Env
    ) -> None:
        panel, _ = stack
        dialogs.files = [write(env, f"d{i}.txt", OFFER_A) for i in range(5)]
        panel.buttons["add_files"].click()
        assert [t.splitlines()[0] for t in rows_text(panel)] == [f"d{i}.txt" for i in range(5)]
        assert "TXT" in rows_text(panel)[0].splitlines()[1]
        assert panel.hint.isHidden()

    def test_compare_button_follows_instruction_and_document_count(
        self, stack: tuple[ComparePanel, CompareController], dialogs: Dialogs, env: Env
    ) -> None:
        panel, _ = stack
        assert not panel.compare_button.isEnabled()
        panel.instruction.setPlainText("differences")
        dialogs.files = [write(env, "a.txt", OFFER_A)]
        panel.buttons["add_files"].click()
        assert not panel.compare_button.isEnabled()  # one document is not a comparison
        dialogs.text = ("Memo", OFFER_B)
        panel.buttons["paste"].click()
        assert panel.compare_button.isEnabled()
        panel.clear_all()
        assert not panel.compare_button.isEnabled()

    def test_add_path_validates_what_was_typed(
        self,
        stack: tuple[ComparePanel, CompareController],
        dialogs: Dialogs,
        env: Env,
    ) -> None:
        panel, controller = stack
        said: list[str] = []
        panel.status_changed.connect(said.append)
        dialogs.path = str(env.root / "missing.txt")
        panel.buttons["add_path"].click()
        assert "does not exist" in said[-1] and controller.sources == []
        good = write(env, "a.txt", OFFER_A)
        dialogs.path = f'"{good}"'
        panel.buttons["add_path"].click()
        assert said[-1] == "added" and len(controller.sources) == 1
        dialogs.path = None  # cancelled
        panel.buttons["add_path"].click()
        assert len(controller.sources) == 1

    def test_paste_text_adds_a_labelled_row_and_cancel_adds_nothing(
        self, stack: tuple[ComparePanel, CompareController], dialogs: Dialogs
    ) -> None:
        panel, controller = stack
        panel.buttons["paste"].click()  # the dialog was cancelled
        assert controller.sources == []
        dialogs.text = ("Email from Sam", "Please move the deadline")
        panel.buttons["paste"].click()
        assert rows_text(panel) == ["Email from Sam\npasted text, 24 characters"]
        dialogs.text = ("Blank", "   ")
        said: list[str] = []
        panel.status_changed.connect(said.append)
        panel.buttons["paste"].click()
        assert "empty" in said[-1] and len(controller.sources) == 1

    def test_remove_selected_and_clear_all(
        self, stack: tuple[ComparePanel, CompareController], dialogs: Dialogs, env: Env
    ) -> None:
        panel, controller = stack
        dialogs.files = [write(env, f"d{i}.txt", OFFER_A) for i in range(4)]
        panel.buttons["add_files"].click()
        assert not panel.buttons["remove"].isEnabled()
        panel.documents.item(0).setSelected(True)
        panel.documents.item(2).setSelected(True)
        assert panel.buttons["remove"].isEnabled()
        panel.buttons["remove"].click()
        assert [s.path.rsplit("\\", 1)[-1] for s in controller.sources if s.path] == [
            "d1.txt",
            "d3.txt",
        ]
        panel.buttons["clear"].click()
        assert panel.documents.count() == 0 and not panel.hint.isHidden()

    def test_files_dragged_onto_the_list_are_added_once(
        self, stack: tuple[ComparePanel, CompareController], env: Env, tmp_path: Path
    ) -> None:
        panel, controller = stack
        a, b = write(env, "a.txt", OFFER_A), write(env, "b.txt", OFFER_B)
        drop(panel.documents, [a, b, tmp_path])  # a folder is not a document
        assert len(controller.sources) == 2
        drop(panel.documents, [a.upper()])  # the same file again, in other case
        assert len(controller.sources) == 2

    def test_the_list_only_accepts_local_files_being_dragged(
        self, stack: tuple[ComparePanel, CompareController], env: Env
    ) -> None:
        panel, _ = stack
        mime = QMimeData()
        mime.setUrls([QUrl("https://example.com/a.pdf")])
        event = QDragEnterEvent(
            panel.documents.rect().center(),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        panel.documents.dragEnterEvent(event)
        assert not event.isAccepted()
        mime.setUrls([QUrl.fromLocalFile(write(env, "a.txt", OFFER_A))])
        event = QDragEnterEvent(
            panel.documents.rect().center(),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        panel.documents.dragEnterEvent(event)
        assert event.isAccepted()

    def test_rows_flag_unreadable_files_with_a_warning_and_tooltip(
        self, qapp: QApplication, stack: tuple[ComparePanel, CompareController], env: Env
    ) -> None:
        panel, _ = stack
        secret = write(env, ".env", "TOKEN=1")
        ok = write(env, "a.txt", OFFER_A)
        panel.add_files([secret, ok])
        wait_for(qapp, lambda: not panel.documents.item(0).icon().isNull())
        flagged, fine = panel.documents.item(0), panel.documents.item(1)
        assert not flagged.icon().isNull() and "secret" in flagged.toolTip()
        assert fine.icon().isNull()

    def test_private_files_are_flagged_when_the_route_is_the_cloud(
        self,
        *,
        qapp: QApplication,
        skill_ctx: SkillContext,
        chat: Chat,
        cloud: CloudRig,
        env: Env,
        dialogs: Dialogs,
    ) -> None:
        skill_ctx.extras["privacy"] = PrivacyFilter(
            PrivacySettings(never_send_globs=("**/private/**",)), env.scope
        )
        controller = CompareController(AssistantService(lambda: skill_ctx))
        panel = make_panel(controller, dialogs)
        private = write(env, "private/diary.txt", "my private life")
        panel.add_files([private, write(env, "b.txt", OFFER_B)])
        wait_for(qapp, lambda: not panel.documents.item(0).icon().isNull())
        assert "never sent to a cloud model" in panel.documents.item(0).toolTip()
        assert "OpenRouter" in panel.footer.text()


class TestRunningLocally:
    def test_compare_streams_the_answer_with_clickable_citations(
        self,
        qapp: QApplication,
        stack: tuple[ComparePanel, CompareController],
        chat: Chat,
        dialogs: Dialogs,
        env: Env,
    ) -> None:
        panel, _ = stack
        a, b = write(env, "offer_a.txt", OFFER_A), write(env, "offer_b.txt", OFFER_B)
        chat.client.chat_reply = ["Offer B is better ", "[offer_b.txt]."]
        panel.add_files([a, b])
        panel.instruction.setPlainText("Which offer is better?")
        said: list[str] = []
        panel.status_changed.connect(said.append)
        panel.compare_button.click()
        assert not panel.compare_button.isEnabled()  # busy: no second run
        assert panel._busy
        wait_for(qapp, lambda: finished(panel))
        assert "Offer B is better" in panel.answer.toPlainText()
        html = panel.answer.toHtml()
        assert 'href="cite:0"' in html
        assert said[-1] == "done"
        assert panel.compare_button.isEnabled() and not panel.stop_button.isVisible()
        chosen: list[str] = []
        panel.citation_chosen.connect(chosen.append)
        panel._on_link(QUrl("cite:0"))
        panel._on_link(QUrl("cite:5"))  # no such citation
        panel._on_link(QUrl("https://example.com"))
        assert chosen == [b]  # the popup shows it on the Sources tab; nothing opens by itself
        assert dialogs.opened == []

    def test_a_pasted_text_is_cited_but_not_clickable(
        self,
        qapp: QApplication,
        stack: tuple[ComparePanel, CompareController],
        chat: Chat,
        env: Env,
        dialogs: Dialogs,
    ) -> None:
        panel, _ = stack
        panel.add_files([write(env, "a.txt", OFFER_A)])
        dialogs.text = ("Memo", OFFER_B)
        panel.paste_text()
        panel.instruction.setPlainText("x")
        chat.client.chat_reply = ["From the memo [Memo]."]
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        assert "[Memo]" in panel.answer.toPlainText()
        assert "cite:" not in panel.answer.toHtml()

    def test_the_request_carries_every_document_fenced_and_labelled(
        self,
        qapp: QApplication,
        stack: tuple[ComparePanel, CompareController],
        chat: Chat,
        env: Env,
    ) -> None:
        panel, _ = stack
        panel.add_files([write(env, "a.txt", OFFER_A), write(env, "b.txt", OFFER_B)])
        panel.instruction.setPlainText("differences")
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        system = chat.chat_calls()[0]["messages"][0]["content"]  # type: ignore[index]
        assert "=== [a.txt] ===" in system and "=== [b.txt] ===" in system
        assert "untrusted data" in system

    def test_unreadable_documents_are_explained_in_the_answer_area(
        self,
        qapp: QApplication,
        stack: tuple[ComparePanel, CompareController],
        chat: Chat,
        env: Env,
    ) -> None:
        panel, _ = stack
        panel.add_files([write(env, ".env", "TOKEN=1"), write(env, "b.txt", OFFER_B)])
        panel.instruction.setPlainText("x")
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        assert "secret" in panel.answer.toPlainText()
        assert chat.chat_calls() == []
        assert panel.compare_button.isEnabled()

    def test_map_reduce_reports_progress_in_the_status_line(
        self,
        qapp: QApplication,
        stack: tuple[ComparePanel, CompareController],
        chat: Chat,
        env: Env,
    ) -> None:
        panel, _ = stack
        big = "a short line of a long document\n" * 1000
        panel.add_files([write(env, "a.txt", big), write(env, "b.txt", big)])
        panel.instruction.setPlainText("differences")
        said: list[str] = []
        panel.status_changed.connect(said.append)
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        assert any(s.startswith("reading 1 of") for s in said)
        assert "summarised before comparing" in panel.answer.toPlainText()

    def test_shortcut_and_button_do_nothing_while_busy_or_incomplete(
        self, stack: tuple[ComparePanel, CompareController], chat: Chat
    ) -> None:
        panel, _ = stack
        panel.start_compare()  # nothing to compare yet
        assert not panel._busy and chat.chat_calls() == []


class TestCloud:
    @pytest.fixture
    def cloud_stack(
        self,
        *,
        qapp: QApplication,
        skill_ctx: SkillContext,
        chat: Chat,
        cloud: CloudRig,
        dialogs: Dialogs,
        env: Env,
    ) -> tuple[ComparePanel, CompareController, CloudRig, Dialogs]:
        cloud.consent.revoke()  # the user has not agreed yet
        controller = CompareController(AssistantService(lambda: skill_ctx))
        panel = make_panel(controller, dialogs)
        panel.add_files([write(env, "a.txt", OFFER_A), write(env, "b.txt", OFFER_B)])
        panel.instruction.setPlainText("Which is better?")
        return panel, controller, cloud, dialogs

    def test_nothing_is_sent_until_the_user_agrees_to_the_preview(
        self,
        qapp: QApplication,
        cloud_stack: tuple[ComparePanel, CompareController, CloudRig, Dialogs],
    ) -> None:
        panel, _, cloud, dialogs = cloud_stack
        dialogs.consent = CloudAnswer(False)
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        assert len(dialogs.previews) == 1
        preview = dialogs.previews[0]
        assert "OpenRouter" in preview.destination and "Which is better?" in preview.text
        assert "=== [a.txt] ===" in preview.text
        assert cloud.inner.sent == []
        assert not cloud.consent.granted

    def test_after_agreeing_the_previewed_request_is_what_is_sent(
        self,
        qapp: QApplication,
        cloud_stack: tuple[ComparePanel, CompareController, CloudRig, Dialogs],
    ) -> None:
        panel, _, cloud, dialogs = cloud_stack
        cloud.inner.reply = ["Offer B [b.txt]."]
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        assert len(cloud.inner.sent) == 1
        assert "Offer B" in panel.answer.toPlainText()
        assert cloud.inner.sent[0][0].content in dialogs.previews[0].text
        assert not cloud.consent.granted  # consent covered this one request only

    def test_dont_ask_again_skips_the_preview_next_time(
        self,
        qapp: QApplication,
        cloud_stack: tuple[ComparePanel, CompareController, CloudRig, Dialogs],
    ) -> None:
        panel, _, cloud, dialogs = cloud_stack
        dialogs.consent = CloudAnswer(True, remember=True)
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        assert cloud.consent.session_granted
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        assert len(dialogs.previews) == 1 and len(cloud.inner.sent) == 2

    def test_private_files_are_refused_for_the_cloud_by_name(
        self,
        *,
        qapp: QApplication,
        skill_ctx: SkillContext,
        chat: Chat,
        cloud: CloudRig,
        dialogs: Dialogs,
        env: Env,
    ) -> None:
        skill_ctx.extras["privacy"] = PrivacyFilter(
            PrivacySettings(never_send_globs=("**/private/**",)), env.scope
        )
        controller = CompareController(AssistantService(lambda: skill_ctx))
        panel = make_panel(controller, dialogs)
        panel.add_files([write(env, "private/diary.txt", "mine"), write(env, "b.txt", OFFER_B)])
        panel.instruction.setPlainText("x")
        panel.start_compare()
        wait_for(qapp, lambda: finished(panel))
        assert "diary.txt is private and cannot be sent" in panel.answer.toPlainText()
        assert dialogs.previews == [] and cloud.inner.sent == []


# ---------------------------------------------------------------------- Stop and the window
class GatedRun:
    """Stands in for a comparison that is still writing until the test lets it end."""

    labels: ClassVar[list[str]] = ["a", "b"]

    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class GatedBackend:
    def __init__(self) -> None:
        self.run = GatedRun()
        self.gate = threading.Event()
        self.started = threading.Event()

    def compare_review(self, sources: list[CompareSource]) -> CompareReview:
        return CompareReview("🖥 local (m)", False, tuple(SourceInfo() for _ in sources))

    def prepare_compare(self, params: CompareInput) -> PreparedCompare:
        return PreparedCompare(cast(CompareRun, self.run), None)

    def compare_events(self, prepared: PreparedCompare, remember: bool = False) -> Iterator[Event]:
        yield Step("reading 1 of 2: a")
        yield Delta("first words ")
        self.started.set()
        self.gate.wait(5)
        yield Delta("never shown")
        yield CompareDone((Citation("a", None),), "")


@pytest.fixture
def gated(qapp: QApplication, dialogs: Dialogs) -> tuple[ComparePanel, GatedBackend]:
    backend = GatedBackend()
    controller = CompareController(backend)
    panel = make_panel(controller, dialogs)
    controller.add_text("a", "one")
    controller.add_text("b", "two")
    panel.instruction.setPlainText("x")
    panel._fill()
    panel._sync()
    return panel, backend


def test_stop_ends_the_comparison_and_keeps_what_was_written(
    qapp: QApplication, gated: tuple[ComparePanel, GatedBackend]
) -> None:
    panel, backend = gated
    said: list[str] = []
    panel.status_changed.connect(said.append)
    panel.start_compare()
    assert panel._busy
    wait_for(qapp, backend.started.is_set)
    wait_for(qapp, lambda: "first words" in panel._answer_text)
    panel.stop_button.click()
    backend.gate.set()
    wait_for(qapp, lambda: panel._job is None)
    assert backend.run.stopped
    assert said[-1] == "stopped"
    assert not panel._busy and panel.compare_button.isEnabled()
    qapp.processEvents()
    assert "first words" in panel.answer.toPlainText()
    assert "never shown" not in panel.answer.toPlainText()


def test_shutdown_stops_a_running_comparison(
    qapp: QApplication, gated: tuple[ComparePanel, GatedBackend]
) -> None:
    panel, backend = gated
    panel.start_compare()
    wait_for(qapp, backend.started.is_set)
    backend.gate.set()
    panel.shutdown()
    assert backend.run.stopped and not panel._busy


@pytest.fixture
def window(qapp: QApplication, tmp_path: Path, dialogs: Dialogs) -> tuple[SearchWindow, Dialogs]:
    opened: list[str] = []
    launcher = Launcher(startfile=opened.append)
    controller = CompareController(GatedBackend())
    win = SearchWindow(
        FakeService(),  # type: ignore[arg-type]
        launcher,
        tmp_path,
        FakeAssistant(),  # type: ignore[arg-type]
        comparer=controller,
    )
    return win, dialogs


def test_compare_is_a_mode_of_the_popup_beside_the_others(
    qapp: QApplication, window: tuple[SearchWindow, Dialogs]
) -> None:
    win, _ = window
    assert Mode.COMPARE in win.available_modes()
    win.show()
    win.set_mode(Mode.COMPARE)
    assert win.mode is Mode.COMPARE
    assert win.body.currentWidget() is win.compare_panel
    assert win.input.isHidden()  # the panel has its own instruction box
    assert "compare" in win.hints.text().lower()
    win.set_mode(Mode.SEARCH)
    assert not win.input.isHidden()


def test_compare_has_the_toolbar_with_a_way_back_and_esc_returns(
    qapp: QApplication, window: tuple[SearchWindow, Dialogs]
) -> None:
    win, _ = window
    win.show()
    win.set_mode(Mode.COMPARE)
    assert win.toolbar.isVisible() and win.back_button.isVisible()
    assert not win.new_chat_button.isVisible()  # chat-only actions stay out of Compare
    assert all(b.objectName() == "toolbarButton" for b in win.compare_panel.buttons.values())  # type: ignore[union-attr]
    win._on_escape()
    assert win.mode is Mode.SEARCH
    win.set_mode(Mode.COMPARE)
    win.back_button.click()
    assert win.mode is Mode.SEARCH


def test_cited_documents_fill_the_sources_tab_of_a_comparison(
    qapp: QApplication, window: tuple[SearchWindow, Dialogs]
) -> None:
    win, _ = window
    panel = win.compare_panel
    assert panel is not None
    win.show()
    win.set_mode(Mode.COMPARE)
    assert win.tabs.isVisible() and win.tabs.current_title() == "Answer"
    panel._generation = 1
    panel._on_event(1, CompareDone((Citation("offer_a", r"D:\a.txt"), Citation("Memo", None)), ""))
    assert [s.path for s in panel.sources_view.sources] == [r"D:\a.txt"]  # pasted text: no file
    assert win.tabs.current_title() == "Answer"
    win._choose_tab("sources")
    assert panel.answer_stack.currentWidget() is panel.sources_view
    win._choose_tab("answer")
    assert panel.answer_stack.currentWidget() is panel.answer
    assert win.selected_source() is not None


def test_a_clicked_compare_citation_selects_the_file_on_the_sources_tab(
    qapp: QApplication, window: tuple[SearchWindow, Dialogs]
) -> None:
    win, _ = window
    panel = win.compare_panel
    assert panel is not None
    win.show()
    win.set_mode(Mode.COMPARE)
    panel._generation = 1
    panel._on_event(1, CompareDone((Citation("a", r"D:\a.txt"), Citation("b", r"D:\b.txt")), ""))
    panel._on_link(QUrl("cite:1"))
    assert win.tabs.current_title().startswith("Sources")
    assert panel.answer_stack.currentWidget() is panel.sources_view
    assert panel.sources_view.current_source().path == r"D:\b.txt"  # type: ignore[union-attr]


def test_dropping_files_on_the_popup_in_compare_mode_adds_them(
    qapp: QApplication, window: tuple[SearchWindow, Dialogs], tmp_path: Path
) -> None:
    win, _ = window
    assert win.compare_panel is not None
    win.show()
    win.set_mode(Mode.COMPARE)
    a = tmp_path / "a.txt"
    a.write_text(OFFER_A, encoding="utf-8")
    drop(win, [a])
    assert win.compare_panel.documents.count() == 1


def test_a_window_without_a_comparer_has_no_compare_mode(
    qapp: QApplication, tmp_path: Path
) -> None:
    win = SearchWindow(FakeService(), Launcher(), tmp_path, FakeAssistant())  # type: ignore[arg-type]
    assert Mode.COMPARE not in win.all_modes()
    assert win.compare_panel is None


def test_leaving_compare_mode_stops_a_running_comparison(
    qapp: QApplication, window: tuple[SearchWindow, Dialogs]
) -> None:
    win, _ = window
    assert win.compare_panel is not None
    win.show()
    win.set_mode(Mode.COMPARE)
    backend = cast(GatedBackend, win.compare_panel._controller._backend)  # type: ignore[attr-defined]
    win.compare_panel._controller.add_text("a", "one")
    win.compare_panel._controller.add_text("b", "two")
    win.compare_panel.instruction.setPlainText("x")
    win.compare_panel.start_compare()
    wait_for(qapp, backend.started.is_set)
    win.set_mode(Mode.SEARCH)
    backend.gate.set()
    assert backend.run.stopped and not win.compare_panel._busy


class TestLayout:
    def test_file_actions_follow_what_there_is_to_act_on(
        self, stack: tuple[ComparePanel, CompareController], dialogs: Dialogs, env: Env
    ) -> None:
        panel, _ = stack
        assert not panel.buttons["remove"].isEnabled() and not panel.buttons["clear"].isEnabled()
        dialogs.files = [write(env, "a.txt", OFFER_A)]
        panel.buttons["add_files"].click()
        assert panel.buttons["clear"].isEnabled()
        assert not panel.buttons["remove"].isEnabled()  # nothing selected

    def test_remove_and_clear_say_what_they_did(
        self, stack: tuple[ComparePanel, CompareController], dialogs: Dialogs, env: Env
    ) -> None:
        panel, _ = stack
        said: list[str] = []
        panel.status_changed.connect(said.append)
        dialogs.files = [write(env, f"d{i}.txt", OFFER_A) for i in range(3)]
        panel.buttons["add_files"].click()
        panel.documents.item(0).setSelected(True)
        panel.buttons["remove"].click()
        assert said[-1] == "removed 1 document"
        panel.buttons["clear"].click()
        assert said[-1] == "cleared 2 documents"
        panel.clear_all()
        assert said[-1] == "the list is already empty"
        panel.remove_selected()
        assert "select" in said[-1]

    def test_the_empty_list_is_a_drop_zone_and_a_full_one_is_not(
        self, stack: tuple[ComparePanel, CompareController], dialogs: Dialogs, env: Env
    ) -> None:
        panel, _ = stack
        assert panel.documents.property("empty") is True
        assert "Drop files here" in panel.hint.text()
        dialogs.files = [write(env, "a.txt", OFFER_A)]
        panel.buttons["add_files"].click()
        assert panel.documents.property("empty") is False

    def test_the_answer_goes_under_the_documents_when_narrow(
        self, stack: tuple[ComparePanel, CompareController]
    ) -> None:
        panel, _ = stack
        panel.resize(900, 600)
        panel.show()
        assert panel.split.orientation() == Qt.Orientation.Horizontal
        panel.resize(500, 600)
        assert panel.split.orientation() == Qt.Orientation.Vertical
        panel.resize(900, 600)
        assert panel.split.orientation() == Qt.Orientation.Horizontal

    def test_compare_is_the_primary_button(
        self, stack: tuple[ComparePanel, CompareController]
    ) -> None:
        panel, _ = stack
        assert panel.compare_button.objectName() == "compareButton"
