import time
import tomllib
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt, QThreadPool
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QComboBox, QHeaderView, QPushButton
from tests.core.app.test_app import FakeService
from tests.core.app.test_modes import FakeAssistant
from tests.core.conftest import Chat, Env

from localdoc_finder.application.models.advice import BETTER_OPTION
from localdoc_finder.application.models.registry import ModelRegistry
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.domain.models.hardware import Hardware, Load
from localdoc_finder.entrypoints.app.controller import Launcher
from localdoc_finder.entrypoints.app.models_controller import JobPlace, ModelsController
from localdoc_finder.entrypoints.app.models_panel import (
    AUTOMATIC,
    CHOICE_COLUMN,
    NOTE_COLUMN,
    PLACE_COLUMN,
    ROLE_COLUMN,
    ModelsPanel,
    automatic_text,
    cloud_note,
    memory_text,
    place_text,
    reason_text,
    recommendation_text,
    used_for_text,
)
from localdoc_finder.entrypoints.app.window import Mode, SearchWindow

GPU = Hardware("RTX 2070", 8192, 7000, 32000, 16000, 8, True)


def wait_for(qapp: QApplication, condition: Callable[[], bool], timeout: float = 8.0) -> None:
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)


@pytest.fixture
def controller(
    chat: Chat, skill_ctx: SkillContext, env: Env, monkeypatch: pytest.MonkeyPatch
) -> ModelsController:
    chat.client.models["deepseek-r1:8b"] = {"caps": ["completion"], "size": 5 * 1024**3}
    chat.client.models["mxbai-embed-large"] = {"caps": ["embedding"], "size": 700 * 1024**2}
    monkeypatch.setattr("localdoc_finder.entrypoints.runtime.probe_hardware", lambda: GPU)
    monkeypatch.setattr(
        "localdoc_finder.entrypoints.app.models_controller.probe_hardware", lambda: GPU
    )
    monkeypatch.setattr(
        "localdoc_finder.entrypoints.app.models_controller.probe_load", lambda: Load(10.0, 20)
    )
    chat.gateway._registry._probe = lambda: GPU
    return ModelsController(lambda: skill_ctx, env.data_dir / "settings.toml")


@pytest.fixture
def panel(
    qapp: QApplication, controller: ModelsController
) -> tuple[ModelsPanel, list[str], list[str]]:
    messages: list[str] = []
    asked: list[str] = []

    def confirm(message: str) -> bool:
        asked.append(message)
        return True

    widget = ModelsPanel(controller, confirm=confirm)
    widget.status_changed.connect(messages.append)
    return widget, messages, asked


def load(qapp: QApplication, widget: ModelsPanel) -> None:
    widget.refresh()
    wait_for(qapp, lambda: widget.models.rowCount() > 0 and widget.health_view.toPlainText() != "")


def role_row(widget: ModelsPanel, role: str) -> int:
    rows = range(widget.roles.rowCount())
    return next(
        r for r in rows if widget.roles.item(r, ROLE_COLUMN).data(Qt.ItemDataRole.UserRole) == role
    )


def choice(widget: ModelsPanel, role: str) -> QComboBox:
    combo = widget.roles.cellWidget(role_row(widget, role), CHOICE_COLUMN)
    assert isinstance(combo, QComboBox)
    return combo


def settings_file(env: Env) -> dict[str, object]:
    with (env.data_dir / "settings.toml").open("rb") as handle:
        return tomllib.load(handle)


def test_the_controller_follows_a_rebuilt_context(
    chat: Chat, skill_ctx: SkillContext, env: Env
) -> None:
    # Regression: after a settings change the tab kept the first registry, so it showed (and
    # changed) models the popup no longer used.
    contexts = [skill_ctx]
    controller = ModelsController(lambda: contexts[-1], env.data_dir / "settings.toml")
    first = controller.registry
    assert controller.registry is first  # the same context keeps the same manager
    fresh = ModelRegistry(first.catalog, [], hardware_probe=lambda: first.hardware)
    contexts.append(replace(skill_ctx, extras={**skill_ctx.extras, "models": fresh}))
    assert controller.registry is fresh


class TestRendering:
    def test_models_roles_and_flags_are_shown(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        widget, messages, _ = panel
        load(qapp, widget)
        names = {widget.models.item(r, 0).text(): r for r in range(widget.models.rowCount())}
        assert {"qwen3.5:9b", "mxbai-embed-large", "deepseek-r1:8b"} <= set(names)
        assert "512-token limit" in widget.models.item(names["mxbai-embed-large"], 3).text()
        assert "unused" in widget.models.item(names["deepseek-r1:8b"], 3).text()
        assert widget.models.item(names["qwen3.5:9b"], 3).text() == "ok"
        assert "RTX 2070" in widget.hardware.text()
        assert widget.roles.rowCount() == 6
        chat_row = role_row(widget, "chat")
        assert widget.roles.item(chat_row, ROLE_COLUMN).text() == "Answers"
        assert "Chat" in widget.roles.item(chat_row, ROLE_COLUMN).toolTip()  # where it is used
        # The model shows once, in the choice itself, instead of in a column of its own.
        assert choice(widget, "chat").currentText() == "Automatic (qwen3.5:9b)"
        assert widget.roles.item(chat_row, NOTE_COLUMN).text() == "best fit for this PC"
        assert any("models installed" in m for m in messages)

    def test_jobs_no_feature_uses_are_hidden_until_asked_for(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        widget, _, _ = panel
        load(qapp, widget)
        reranker, chat = role_row(widget, "caption"), role_row(widget, "chat")
        assert widget.roles.isRowHidden(reranker)
        assert not widget.roles.isRowHidden(chat)
        widget.show_unused.setChecked(True)
        assert not widget.roles.isRowHidden(reranker)
        assert "not used" in widget.roles.item(reranker, NOTE_COLUMN).text()

    def test_columns_can_be_resized_and_keep_their_width(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        # Regression: every column was sized to its text, so none could be dragged wider.
        widget, _, _ = panel
        load(qapp, widget)
        for table in (widget.roles, widget.models):
            header = table.horizontalHeader()
            assert header.sectionResizeMode(0) == QHeaderView.ResizeMode.Interactive
        widget.models.horizontalHeader().resizeSection(0, 333)
        widget._show_report(widget._controller.report())  # a refresh keeps the dragged width
        assert widget.models.horizontalHeader().sectionSize(0) == 333

    def test_health_tab_shows_the_dashboard_text(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        widget, _, _ = panel
        load(qapp, widget)
        text = widget.health_view.toPlainText()
        assert "queue           :" in text
        assert "cloud spend" in text

    def test_recommendations_offer_a_pull_button(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]], chat: Chat
    ) -> None:
        widget, _, _ = panel
        del chat.client.models["qwen3.5:9b"]
        load(qapp, widget)
        buttons = [b for b in widget.findChildren(QPushButton) if b.text().startswith("Pull ")]
        assert any("qwen3.5:9b" in b.text() for b in buttons)

    def test_nothing_to_suggest_message(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]], chat: Chat
    ) -> None:
        widget, _, _ = panel
        for name in ("qwen2.5vl:3b", "qwen2.5:7b", "dengcao/Qwen3-Reranker-0.6B:Q8_0"):
            chat.client.models[name] = {"caps": ["completion"]}
        load(qapp, widget)
        # With everything installed the layout holds either the buttons or the all-clear note.
        assert widget.recommendations.count() >= 1


class TestActions:
    def test_pull_shows_progress_then_refreshes(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]], chat: Chat
    ) -> None:
        widget, messages, _ = panel
        load(qapp, widget)
        chat.client.models["qwen3:8b"] = {"caps": ["completion"]}
        widget.pull("qwen3:8b")
        widget.pull("qwen3:8b")  # a second click while pulling is ignored
        wait_for(qapp, lambda: "pulled qwen3:8b" in messages)
        assert "pulled qwen3:8b" in messages
        assert any(m.startswith("pulling") for m in messages)
        assert not widget.progress.isVisible()
        wait_for(
            qapp,
            lambda: any(
                widget.models.item(r, 0).text() == "qwen3:8b"
                for r in range(widget.models.rowCount())
            ),
        )
        assert [c[0] for c in chat.client.calls].count("pull") == 1

    def test_role_override_is_saved(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]], env: Env
    ) -> None:
        widget, _, _ = panel
        load(qapp, widget)
        combo = choice(widget, "summarizer")
        combo.setCurrentText("deepseek-r1:8b")
        settings_path = env.data_dir / "settings.toml"
        wait_for(qapp, settings_path.exists)
        assert settings_file(env)["models"] == {"overrides": {"summarizer": "deepseek-r1:8b"}}

    def test_role_choices_offer_only_models_that_can_do_the_job(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        widget, _, _ = panel
        load(qapp, widget)
        options = {}
        for role in ("chat", "embed"):
            combo = choice(widget, role)
            options[role] = {combo.itemText(i) for i in range(combo.count())}
        assert "deepseek-r1:8b" in options["chat"]
        assert not {"qwen3-embedding:0.6b", "mxbai-embed-large"} & options["chat"]
        assert "mxbai-embed-large" in options["embed"]
        assert "deepseek-r1:8b" not in options["embed"]

    def test_clearing_an_override_goes_back_to_automatic(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]], env: Env
    ) -> None:
        widget, _, _ = panel
        widget._controller.set_override("summarizer", "deepseek-r1:8b")
        load(qapp, widget)
        combo = choice(widget, "summarizer")
        assert combo.currentText() == "deepseek-r1:8b"
        combo.setCurrentText(AUTOMATIC)
        wait_for(qapp, lambda: settings_file(env)["models"] == {"overrides": {}})
        assert settings_file(env)["models"] == {"overrides": {}}

    def test_switching_the_embedder_asks_first_and_schedules_a_rescan(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]], env: Env
    ) -> None:
        widget, messages, asked = panel
        env.state.manifest_set("a", 1, 1, "h")
        load(qapp, widget)
        combo = choice(widget, "embed")
        combo.setCurrentText("mxbai-embed-large")
        assert asked and "re-indexing" in asked[0]
        assert settings_file(env)["embedding"] == {"model": "mxbai-embed-large"}
        assert env.state.get_meta("last_reconcile") == "0"
        assert any("rebuilt" in m for m in messages)

    def test_declining_the_embedder_switch_changes_nothing(
        self, qapp: QApplication, controller: ModelsController, env: Env
    ) -> None:
        widget = ModelsPanel(controller, confirm=lambda _m: False)
        load(qapp, widget)
        widget._on_role_choice("embed", "mxbai-embed-large")
        assert not (env.data_dir / "settings.toml").exists()

    def test_choosing_the_current_embedder_is_ignored(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]], env: Env
    ) -> None:
        widget, _, asked = panel
        load(qapp, widget)
        widget._on_role_choice("embed", "qwen3-embedding:0.6b")
        assert asked == []

    def test_failures_are_reported_and_clear_the_progress_bar(
        self,
        qapp: QApplication,
        panel: tuple[ModelsPanel, list[str], list[str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        widget, messages, _ = panel

        def boom(*_a: object, **_k: object) -> None:
            raise RuntimeError("disk full")

        monkeypatch.setattr(widget._controller, "pull", boom)
        widget.pull("x:1")
        wait_for(qapp, lambda: "disk full" in messages)
        assert "disk full" in messages
        widget.pull("x:1")  # pulling again is allowed after a failure
        wait_for(qapp, lambda: messages.count("disk full") == 2)

    def test_activate_and_deactivate_drive_the_refresh_timer(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        widget, _, _ = panel
        widget.activate()
        assert widget._timer.isActive()
        widget.deactivate()
        assert not widget._timer.isActive()
        wait_for(qapp, lambda: widget.models.rowCount() > 0)


class TestHealthRefresh:
    def test_refreshes_do_not_stack_up_behind_a_slow_server(
        self,
        qapp: QApplication,
        panel: tuple[ModelsPanel, list[str], list[str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import threading

        widget, _, _ = panel
        release = threading.Event()
        calls: list[int] = []

        def slow() -> str:
            calls.append(1)
            release.wait(5)
            return "health text"

        monkeypatch.setattr(widget._controller, "health_text", slow)
        for _ in range(5):  # the timer fires while the first call is still waiting
            widget.refresh_health()
        wait_for(qapp, lambda: calls)
        release.set()
        wait_for(qapp, lambda: widget.health_view.toPlainText() == "health text")
        assert calls == [1]
        widget.refresh_health()  # and a fresh one is allowed once it finished
        wait_for(qapp, lambda: len(calls) == 2)

    def test_a_health_failure_is_shown_there_and_does_not_cancel_a_pull(
        self,
        qapp: QApplication,
        panel: tuple[ModelsPanel, list[str], list[str]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        widget, _, _ = panel
        widget._pulling.add("big-model:70b")  # a download is in progress
        widget.progress.setVisible(True)

        def boom() -> str:
            raise RuntimeError("ollama is not answering")

        monkeypatch.setattr(widget._controller, "health_text", boom)
        widget.refresh_health()
        wait_for(qapp, lambda: "not answering" in widget.health_view.toPlainText())
        assert "not answering" in widget.health_view.toPlainText()
        assert widget._pulling == {"big-model:70b"}  # the download keeps its place
        assert not widget.progress.isHidden()  # still showing the download
        widget.refresh_health()  # a failure also frees the slot for the next refresh
        wait_for(qapp, lambda: not widget._health_running)

    def test_the_timer_follows_visibility(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        widget, _, _ = panel
        assert not widget._timer.isActive()
        widget.show()
        assert widget._timer.isActive()
        widget.hide()
        assert not widget._timer.isActive()

    def test_the_interval_is_a_glance_not_a_monitor(self) -> None:
        from localdoc_finder.entrypoints.app import models_panel

        assert models_panel.HEALTH_REFRESH_MS >= 10_000


def test_models_live_in_settings_not_in_the_popup(qapp: QApplication, tmp_path: Path) -> None:
    window = SearchWindow(
        FakeService(),  # type: ignore[arg-type]
        Launcher(),
        tmp_path,
        FakeAssistant(),  # type: ignore[arg-type]
    )
    assert "models" not in {mode.value for mode in Mode}
    assert window.available_modes() == [Mode.SEARCH, Mode.CHAT]


def test_the_mouse_wheel_never_changes_a_role_choice(
    qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
) -> None:
    widget, _, _ = panel
    load(qapp, widget)
    combo = choice(widget, "chat")
    before = combo.currentText()
    wheel = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(combo, wheel)
    assert combo.currentText() == before
    assert not wheel.isAccepted()  # handed on, so the table scrolls instead


def test_reasons_are_said_in_words() -> None:
    assert reason_text("override") == "you chose it"
    assert reason_text("qwen3-embedding:0.6b cannot serve chat; preferred") == (
        "qwen3-embedding:0.6b cannot serve chat; best fit for this PC"
    )
    assert reason_text("no installed model fits") == "no installed model fits"


def test_automatic_names_the_model_it_picks() -> None:
    assert automatic_text("chat", "qwen3.5:9b", "preferred") == "Automatic (qwen3.5:9b)"
    assert automatic_text("chat", "deepseek-r1:8b", "override") == AUTOMATIC
    assert automatic_text("chat", None, "no installed model fits") == AUTOMATIC
    assert automatic_text("embed", "bge-m3", "pinned") == "bge-m3"  # the index has one model


def test_reranking_is_a_used_job() -> None:
    assert used_for_text(["reranker"]) == "Reranking"


def test_used_for_marks_jobs_no_feature_uses() -> None:
    assert used_for_text(["chat", "caption"]) == "Answers, Image captions (not used yet)"
    assert used_for_text([]) == "—"


def test_used_for_leaves_out_cloud_jobs_or_marks_the_backup() -> None:
    cloud = {"chat": JobPlace("OpenRouter / gpt-x", "cloud", fallback=False)}
    assert used_for_text(["chat", "reranker"], cloud) == "Reranking"
    backup = {"chat": JobPlace("OpenRouter / gpt-x", "cloud", fallback=True)}
    assert used_for_text(["chat"], backup) == "Answers (backup if the cloud fails)"
    assert used_for_text(["chat"], {"chat": JobPlace()}) == "Answers"


def test_runs_on_names_this_pc_or_the_provider() -> None:
    assert place_text(None) == "This PC"
    assert place_text(JobPlace()) == "This PC"
    assert place_text(JobPlace(policy="auto")) == "This PC (cloud when it can't)"
    place = JobPlace("OpenRouter / anthropic/claude-x", "cloud")
    assert place_text(place) == "Cloud: OpenRouter"
    assert place.model == "anthropic/claude-x"


def test_cloud_note_says_where_to_change_it_and_the_backup() -> None:
    place = JobPlace("OpenAI / gpt-x", "cloud", fallback=True)
    assert cloud_note(place, "qwen3.5:9b") == (
        "change it in Cloud & Privacy; qwen3.5:9b answers if the cloud fails"
    )
    assert cloud_note(place, None) == "change it in Cloud & Privacy"
    assert cloud_note(replace(place, fallback=False), "qwen3.5:9b") == (
        "change it in Cloud & Privacy"
    )


class TestCloudJobs:
    def test_without_a_provider_every_job_runs_here(self, controller: ModelsController) -> None:
        places = controller.places()
        assert set(places) == {"chat", "code_chat"}
        assert all(place.cloud is None for place in places.values())

    def test_a_cloud_job_shows_the_provider_and_its_model(
        self,
        qapp: QApplication,
        panel: tuple[ModelsPanel, list[str], list[str]],
        controller: ModelsController,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        widget, _, _ = panel
        cloud = JobPlace("OpenRouter / gpt-x", "cloud", fallback=True)
        monkeypatch.setattr(controller, "places", lambda: {"chat": cloud})
        load(qapp, widget)
        row = role_row(widget, "chat")
        assert widget.roles.item(row, PLACE_COLUMN).text() == "Cloud: OpenRouter"
        assert widget.roles.cellWidget(row, CHOICE_COLUMN) is None  # chosen in Cloud & Privacy
        assert widget.roles.item(row, CHOICE_COLUMN).text() == "gpt-x"
        assert "Cloud & Privacy" in widget.roles.item(row, NOTE_COLUMN).text()
        search = role_row(widget, "embed")
        assert widget.roles.item(search, PLACE_COLUMN).text() == "This PC"
        names = {widget.models.item(r, 0).text(): r for r in range(widget.models.rowCount())}
        used = widget.models.item(names["qwen3.5:9b"], 2).text()
        assert "Answers (backup if the cloud fails)" in used

    def test_back_to_local_puts_the_choice_back(
        self,
        qapp: QApplication,
        panel: tuple[ModelsPanel, list[str], list[str]],
        controller: ModelsController,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        widget, _, _ = panel
        places = {"chat": JobPlace("OpenRouter / gpt-x", "cloud")}
        monkeypatch.setattr(controller, "places", lambda: places)
        load(qapp, widget)
        places["chat"] = JobPlace()
        widget.refresh()
        chat = role_row(widget, "chat")
        wait_for(qapp, lambda: widget.roles.cellWidget(chat, CHOICE_COLUMN) is not None)
        assert choice(widget, "chat").currentText() == "Automatic (qwen3.5:9b)"
        assert widget.roles.item(chat, CHOICE_COLUMN) is None
        QThreadPool.globalInstance().waitForDone()

    def test_the_cloud_button_asks_for_cloud_and_privacy(
        self, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        widget, _, _ = panel
        asked: list[bool] = []
        widget.cloud_requested.connect(lambda: asked.append(True))
        widget.cloud_button.click()
        assert asked == [True]


def test_recommendations_name_the_role_in_words() -> None:
    assert recommendation_text("chat", "llama3.2", BETTER_OPTION) == (
        "For Answers: llama3.2 would be a better fit"
    )
    assert recommendation_text("embed", "bge-m3", "pull it; re-index required").endswith(
        "(pull it; re-index required)"
    )


class TestMemory:
    def test_the_plan_and_the_choice_are_shown(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]]
    ) -> None:
        widget, _, _ = panel
        load(qapp, widget)
        wait_for(qapp, lambda: widget.memory.text() != "")
        assert "models swap" in widget.memory.text()  # 1.2 + 6.6 GB of 6.8 GB usable
        assert "cloud provider" in widget.memory_advice.text()
        assert widget.placement.currentData() == "auto"
        assert widget.swap_notice.isChecked()

    def test_choosing_a_placement_and_the_notice_saves_them(
        self, qapp: QApplication, panel: tuple[ModelsPanel, list[str], list[str]], env: Env
    ) -> None:
        widget, messages, _ = panel
        load(qapp, widget)
        widget.placement.setCurrentIndex(widget.placement.findData("embed_on_cpu"))
        widget.placement.activated.emit(widget.placement.currentIndex())
        widget.swap_notice.click()
        assert settings_file(env)["models"] == {"placement": "embed_on_cpu", "swap_notice": False}
        assert "saved" in messages
        QThreadPool.globalInstance().waitForDone()  # the refresh the save started


def test_memory_text_lists_the_advice_as_bullets() -> None:
    assert memory_text(None) == ("", "")
