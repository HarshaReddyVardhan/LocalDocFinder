"""Settings -> Cloud & Privacy: pick which jobs the provider does (Search, Ask & Chat, Match)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from tests.core.app.test_models_panel import GPU, load, role_row, wait_for
from tests.core.conftest import Chat, Env
from tests.core.providers.cloud_fakes import FakeCloudClient

from localdoc_finder.app.cloud_search import (
    ALREADY_TEXT,
    NO_LOCAL_MODEL,
    CloudSearchController,
)
from localdoc_finder.app.cloud_tab import CloudTab
from localdoc_finder.app.models_controller import ModelsController
from localdoc_finder.app.models_panel import (
    CHOICE_COLUMN,
    NOTE_COLUMN,
    PLACE_COLUMN,
    ModelsPanel,
)
from localdoc_finder.app.settings_controller import SettingsController
from localdoc_finder.app.settings_window import SettingsWindow
from localdoc_finder.core.models.catalog import ROLE_EMBED
from localdoc_finder.core.models.hardware import Load
from localdoc_finder.core.models.manager import ModelChangeError
from localdoc_finder.core.providers.openai_compat import OpenAICompatibleProvider
from localdoc_finder.core.secrets import MemoryKeyStore
from localdoc_finder.core.settings import (
    CloudProviderSettings,
    CloudSettings,
    SettingsError,
    load_settings,
)
from localdoc_finder.core.skills.base import SkillContext

LOCAL_EMBEDDER = "qwen3-embedding:0.6b"
CLOUD_EMBEDDER = "text-embedding-3-small"


@pytest.fixture
def client() -> FakeCloudClient:
    fake = FakeCloudClient()
    fake.model_entries = [
        SimpleNamespace(id="gpt-4o-mini"),
        SimpleNamespace(id="text-embedding-3-large"),
        SimpleNamespace(id="whisper-1"),
    ]
    return fake


@pytest.fixture
def changes() -> list[int]:
    return []


@pytest.fixture
def ctx(skill_ctx: SkillContext, env: Env) -> SkillContext:
    """The app's context for a settings file that already names the providers (labels shown)."""
    cloud = CloudSettings(
        providers={
            "openai": CloudProviderSettings(
                base_url="https://api.openai.com/v1", preset="openai", label="OpenAI"
            )
        },
        active="openai",
    )
    return replace(skill_ctx, settings=env.settings.model_copy(update={"cloud": cloud}))


@pytest.fixture
def models(
    chat: Chat, ctx: SkillContext, env: Env, monkeypatch: pytest.MonkeyPatch, changes: list[int]
) -> ModelsController:
    monkeypatch.setattr("localdoc_finder.core.models.registry.probe_hardware", lambda: GPU)
    monkeypatch.setattr("localdoc_finder.core.health.probe_hardware", lambda: GPU)
    monkeypatch.setattr("localdoc_finder.core.health.probe_load", lambda: Load(10.0, 20))
    chat.gateway._registry._probe = lambda: GPU
    return ModelsController(lambda: ctx, env.data_dir / "settings.toml", lambda: changes.append(1))


@pytest.fixture
def controller(env: Env, client: FakeCloudClient, changes: list[int]) -> SettingsController:
    def factory(name: str, cfg: CloudProviderSettings, key: str) -> OpenAICompatibleProvider:
        return OpenAICompatibleProvider(name, cfg, key, client=client)

    return SettingsController(
        env.data_dir / "settings.toml",
        env.state,
        MemoryKeyStore(),
        make_provider=factory,
        on_changed=lambda: changes.append(1),
    )


@pytest.fixture
def search(controller: SettingsController, models: ModelsController) -> CloudSearchController:
    controller.add_provider("openai", "sk-1")
    return CloudSearchController(controller, models)


def saved_embedding(controller: SettingsController) -> tuple[str, str | None]:
    embedding = controller.settings().embedding
    return embedding.model, embedding.provider


# ------------------------------------------------------------------ controller
class TestJobRouting:
    def test_ticking_ask_and_chat_sends_chat_and_code_chat_to_the_cloud(
        self, controller: SettingsController
    ) -> None:
        controller.add_provider("openai", "sk-1")
        controller.set_cloud_job("chat", True)
        cloud = controller.settings().cloud
        assert (cloud.policy("chat"), cloud.policy("code_chat")) == ("cloud", "cloud")

    def test_unticking_stores_an_explicit_local(self, controller: SettingsController) -> None:
        controller.add_provider("openai", "sk-1")
        controller.set_cloud_job("match_scorer", False)
        assert controller.settings().cloud.routing["match_scorer"] == "local"


class TestRemovingTheProviderThatRunsSearch:
    def test_it_is_blocked_with_a_clear_message_and_keeps_the_key(
        self, search: CloudSearchController, controller: SettingsController
    ) -> None:
        search.apply(search.plan_enable("openai", CLOUD_EMBEDDER))
        assert controller.removal_blocker("openai") == (
            "Search uses OpenAI: switch Search back to this PC first"
        )
        with pytest.raises(SettingsError, match="switch Search back to this PC first"):
            controller.remove_provider("openai")
        assert "openai" in controller.settings().cloud.providers
        assert controller.key_statuses()[0].has_key

    def test_it_is_allowed_once_search_is_back_on_this_pc(
        self, search: CloudSearchController, controller: SettingsController
    ) -> None:
        assert controller.removal_blocker("openai") is None
        controller.remove_provider("openai")
        assert controller.settings().cloud.providers == {}


class TestSearchState:
    def test_a_provider_that_embeds_is_supported_with_the_presets_model(
        self, search: CloudSearchController
    ) -> None:
        state = search.state("openai")
        assert (state.supported, state.enabled, state.model) == (True, False, CLOUD_EMBEDDER)

    def test_a_provider_without_embeddings_is_not(
        self, search: CloudSearchController, controller: SettingsController
    ) -> None:
        controller.add_provider("groq", "sk-g")
        assert not search.state("groq").supported
        assert search.no_embedding_text("groq") == "Groq has no embedding models"

    def test_enabled_follows_the_saved_embedder(self, search: CloudSearchController) -> None:
        search.apply(search.plan_enable("openai", "text-embedding-3-large"))
        state = search.state("openai")
        assert (state.enabled, state.model) == (True, "text-embedding-3-large")

    def test_embedding_models_are_listed_by_id(self, search: CloudSearchController) -> None:
        ids = [m.id for m in search.list_models("openai")]
        assert ids == ["text-embedding-3-large", CLOUD_EMBEDDER]  # listed + the preset's own


class TestSwitchingSearchToTheCloud:
    def test_the_plan_says_what_is_sent_and_what_is_rebuilt(
        self, search: CloudSearchController
    ) -> None:
        plan = search.plan_enable("openai", CLOUD_EMBEDDER)
        assert plan.provider == "openai" and plan.model == CLOUD_EMBEDDER
        assert "re-indexing" in plan.message
        assert "(ID numbers masked; never-send files excluded) is sent to OpenAI" in plan.message
        assert "every search query is sent too" in plan.message
        assert "offline it finds keyword matches only" in plan.message

    def test_applying_it_pins_the_provider_and_tells_the_app(
        self,
        search: CloudSearchController,
        controller: SettingsController,
        models: ModelsController,
        changes: list[int],
    ) -> None:
        before = len(changes)
        search.apply(search.plan_enable("openai", CLOUD_EMBEDDER))
        assert saved_embedding(controller) == (CLOUD_EMBEDDER, "openai")
        assert models.registry.embed_provider == "openai"
        assert len(changes) > before  # the context is rebuilt: search embeds in the cloud

    def test_a_provider_that_cannot_embed_is_refused(
        self, search: CloudSearchController, controller: SettingsController
    ) -> None:
        controller.add_provider("groq", "sk-g")
        with pytest.raises(SettingsError, match="Groq has no embedding models"):
            search.plan_enable("groq", "anything")

    def test_a_model_must_be_chosen(self, search: CloudSearchController) -> None:
        with pytest.raises(SettingsError, match="choose an embedding model"):
            search.plan_enable("openai", "  ")

    def test_choosing_the_model_already_in_use_is_not_a_change(
        self, search: CloudSearchController
    ) -> None:
        search.apply(search.plan_enable("openai", CLOUD_EMBEDDER))
        with pytest.raises(SettingsError, match=ALREADY_TEXT):
            search.plan_enable("openai", CLOUD_EMBEDDER)

    def test_a_provider_the_manager_does_not_know_is_refused(
        self, search: CloudSearchController, controller: SettingsController
    ) -> None:
        # The manager reads the saved providers, so a removed one cannot be switched to.
        controller.remove_provider("openai")
        with pytest.raises((SettingsError, ModelChangeError)):
            search.plan_enable("openai", CLOUD_EMBEDDER)


class TestSwitchingSearchBackToThisPc:
    def test_it_picks_the_best_installed_embedding_model(
        self, search: CloudSearchController, controller: SettingsController
    ) -> None:
        search.apply(search.plan_enable("openai", CLOUD_EMBEDDER))
        plan = search.plan_disable()
        assert plan.provider is None and plan.model == LOCAL_EMBEDDER
        assert "re-indexing" in plan.message
        assert f"Search will run on this PC with {LOCAL_EMBEDDER} again" in plan.message
        search.apply(plan)
        assert saved_embedding(controller) == (LOCAL_EMBEDDER, None)

    def test_it_refuses_when_no_embedding_model_is_installed(
        self, search: CloudSearchController, chat: Chat, controller: SettingsController
    ) -> None:
        search.apply(search.plan_enable("openai", CLOUD_EMBEDDER))
        del chat.client.models[LOCAL_EMBEDDER]
        with pytest.raises(SettingsError, match="install a local embedding model first") as info:
            search.plan_disable()
        assert str(info.value) == NO_LOCAL_MODEL
        assert saved_embedding(controller) == (CLOUD_EMBEDDER, "openai")  # nothing changed


# ------------------------------------------------------------------ the tab
class Asked:
    """A ``confirm_search`` stand-in that records the question and answers as told."""

    def __init__(self) -> None:
        self.questions: list[str] = []
        self.answer = True

    def __call__(self, message: str) -> bool:
        self.questions.append(message)
        return self.answer


@pytest.fixture
def asked() -> Asked:
    return Asked()


@pytest.fixture
def tab(
    qapp: QApplication,
    controller: SettingsController,
    search: CloudSearchController,
    asked: Asked,
    messages: list[str],
) -> CloudTab:
    widget = CloudTab(
        controller,
        search=search,
        confirm_search=asked,
        confirm_remove=lambda _label: pytest.fail("the user must not be asked about removing"),
    )
    widget.message.connect(messages.append)
    return widget


@pytest.fixture
def messages() -> list[str]:
    return []


def listed(qapp: QApplication, tab: CloudTab) -> None:
    tab.load_models()
    wait_for(qapp, lambda: tab._embed_loading is None and tab.jobs.search_model.combo.count() > 0)


class TestChecksFollowRouting:
    def test_they_show_the_saved_policies(
        self, tab: CloudTab, controller: SettingsController
    ) -> None:
        controller.set_cloud_routing("chat", "cloud")
        controller.set_cloud_routing("match_scorer", "auto")
        tab.refresh()
        assert tab.jobs.chat.checkState() == Qt.CheckState.Checked
        assert tab.jobs.match.checkState() == Qt.CheckState.PartiallyChecked
        assert tab.jobs.match.toolTip() == "cloud when this PC can't"
        controller.set_cloud_routing("chat", "local")
        tab.refresh()
        assert tab.jobs.chat.checkState() == Qt.CheckState.Unchecked

    def test_the_title_names_the_provider(self, tab: CloudTab) -> None:
        assert tab.jobs.title.text() == "Use OpenAI for"
        assert tab.jobs.chat.text() == "Ask && Chat"

    def test_ticking_ask_and_chat_saves_cloud_for_chat_and_code_chat(
        self, tab: CloudTab, controller: SettingsController
    ) -> None:
        controller.set_cloud_job("chat", False)
        tab.refresh()
        tab.jobs.chat.click()
        cloud = controller.settings().cloud
        assert cloud.routing["chat"] == cloud.routing["code_chat"] == "cloud"
        assert tab.routing.chat.currentData() == "cloud"  # the combo follows the checkbox

    def test_a_new_provider_starts_ticked_as_routing_defaults_to_the_cloud(
        self, tab: CloudTab
    ) -> None:
        assert tab.jobs.chat.checkState() == Qt.CheckState.Checked
        assert tab.jobs.match.checkState() == Qt.CheckState.Checked

    def test_unticking_it_saves_an_explicit_local(
        self, tab: CloudTab, controller: SettingsController
    ) -> None:
        tab.jobs.chat.click()
        cloud = controller.settings().cloud
        assert cloud.routing["chat"] == cloud.routing["code_chat"] == "local"
        assert tab.jobs.chat.checkState() == Qt.CheckState.Unchecked
        assert tab.routing.chat.currentData() == "local"

    def test_a_click_on_a_partly_ticked_box_ticks_it(
        self, tab: CloudTab, controller: SettingsController
    ) -> None:
        controller.set_cloud_routing("match_scorer", "auto")
        tab.refresh()
        tab.jobs.match.click()
        assert controller.settings().cloud.policy("match_scorer") == "cloud"
        assert tab.jobs.match.checkState() == Qt.CheckState.Checked

    def test_match_has_its_own_box(self, tab: CloudTab, controller: SettingsController) -> None:
        controller.set_cloud_job("chat", False)
        controller.set_cloud_job("match_scorer", False)
        tab.refresh()
        tab.jobs.match.click()
        cloud = controller.settings().cloud
        assert cloud.policy("match_scorer") == "cloud"
        assert cloud.policy("chat") == "local"

    def test_the_combos_move_the_checkboxes(self, tab: CloudTab) -> None:
        tab.routing.chat.setCurrentIndex(tab.routing.chat.findData("local"))
        tab.routing.chat.activated.emit(tab.routing.chat.currentIndex())
        assert tab.jobs.chat.checkState() == Qt.CheckState.Unchecked
        tab.routing.match.setCurrentIndex(tab.routing.match.findData("auto"))
        tab.routing.match.activated.emit(tab.routing.match.currentIndex())
        assert tab.jobs.match.checkState() == Qt.CheckState.PartiallyChecked

    def test_the_other_routing_options_start_folded_away(self, tab: CloudTab) -> None:
        assert tab.routing.isHidden() and not tab.more_routing.isChecked()
        tab.more_routing.click()
        assert not tab.routing.isHidden()
        tab.more_routing.click()
        assert tab.routing.isHidden()


class TestSearchBox:
    def test_it_is_disabled_with_a_reason_for_a_provider_without_embeddings(
        self, tab: CloudTab, controller: SettingsController
    ) -> None:
        controller.add_provider("groq", "sk-g")
        controller.set_active_provider("groq")
        tab.refresh()
        assert not tab.jobs.search.isEnabled()
        assert tab.jobs.search.toolTip() == "Groq has no embedding models"
        assert tab.jobs.search_row.isHidden()

    def test_it_is_offered_for_a_provider_that_embeds(self, tab: CloudTab) -> None:
        assert tab.jobs.search.isEnabled() and not tab.jobs.search.isChecked()
        assert not tab.jobs.search_row.isHidden()

    def test_it_is_not_offered_where_the_embedder_cannot_be_switched(
        self, qapp: QApplication, controller: SettingsController
    ) -> None:
        controller.add_provider("openai", "sk-1")
        wizard_tab = CloudTab(controller)  # the setup wizard has no model manager
        assert wizard_tab.jobs.search.isHidden() and wizard_tab.jobs.search_row.isHidden()
        assert not wizard_tab.jobs.chat.isHidden()

    def test_the_models_are_listed_and_the_presets_one_is_picked(
        self, qapp: QApplication, tab: CloudTab
    ) -> None:
        listed(qapp, tab)
        picker = tab.jobs.search_model
        assert [picker.combo.itemText(i) for i in range(picker.combo.count())] == [
            "text-embedding-3-large",
            CLOUD_EMBEDDER,
        ]
        assert picker.current_id() == CLOUD_EMBEDDER

    def test_ticking_it_asks_with_the_full_picture_and_then_switches(
        self, tab: CloudTab, asked: Asked, controller: SettingsController, messages: list[str]
    ) -> None:
        tab.jobs.search.click()
        assert len(asked.questions) == 1
        question = asked.questions[0]
        assert "re-indexing" in question and "sent to OpenAI" in question
        assert saved_embedding(controller) == (CLOUD_EMBEDDER, "openai")
        assert tab.jobs.search.isChecked()
        assert any("index is rebuilt" in m for m in messages)

    def test_saying_no_puts_the_box_back_and_changes_nothing(
        self, tab: CloudTab, asked: Asked, controller: SettingsController
    ) -> None:
        asked.answer = False
        tab.jobs.search.click()
        assert not tab.jobs.search.isChecked()
        assert saved_embedding(controller) == (LOCAL_EMBEDDER, None)

    def test_changing_the_model_while_on_asks_again(
        self, qapp: QApplication, tab: CloudTab, asked: Asked, controller: SettingsController
    ) -> None:
        listed(qapp, tab)
        tab.jobs.search.click()
        tab.jobs.search_model.combo.setEditText("text-embedding-3-large")
        tab.jobs.search_model._commit()
        assert len(asked.questions) == 2
        assert saved_embedding(controller) == ("text-embedding-3-large", "openai")

    def test_refusing_a_model_change_restores_the_saved_model(
        self, tab: CloudTab, asked: Asked, controller: SettingsController
    ) -> None:
        tab.jobs.search.click()
        asked.answer = False
        tab.jobs.search_model.combo.setEditText("text-embedding-3-large")
        tab.jobs.search_model._commit()
        assert tab.jobs.search_model.current_id() == CLOUD_EMBEDDER
        assert saved_embedding(controller) == (CLOUD_EMBEDDER, "openai")

    def test_picking_a_model_while_off_changes_nothing_yet(
        self, tab: CloudTab, asked: Asked, controller: SettingsController
    ) -> None:
        tab.jobs.search_model.combo.setEditText("text-embedding-3-large")
        tab.jobs.search_model._commit()
        assert asked.questions == []
        assert saved_embedding(controller) == (LOCAL_EMBEDDER, None)
        tab.jobs.search.click()  # the picked model is the one Search switches to
        assert saved_embedding(controller) == ("text-embedding-3-large", "openai")

    def test_ticking_it_with_no_model_says_so(
        self, tab: CloudTab, asked: Asked, messages: list[str]
    ) -> None:
        tab.jobs.search_model.combo.setEditText("")
        tab.jobs.search.click()
        assert messages[-1] == "choose an embedding model first"
        assert asked.questions == [] and not tab.jobs.search.isChecked()

    def test_unticking_it_goes_back_to_the_local_model_after_asking(
        self, tab: CloudTab, asked: Asked, controller: SettingsController
    ) -> None:
        tab.jobs.search.click()
        tab.jobs.search.click()
        assert len(asked.questions) == 2
        assert f"with {LOCAL_EMBEDDER} again" in asked.questions[1]
        assert saved_embedding(controller) == (LOCAL_EMBEDDER, None)
        assert not tab.jobs.search.isChecked()

    def test_unticking_it_with_no_local_model_installed_refuses_and_stays_on(
        self,
        tab: CloudTab,
        asked: Asked,
        chat: Chat,
        controller: SettingsController,
        messages: list[str],
    ) -> None:
        tab.jobs.search.click()
        del chat.client.models[LOCAL_EMBEDDER]
        asked.questions.clear()
        tab.jobs.search.click()
        assert messages[-1] == "install a local embedding model first (Models & Health)"
        assert asked.questions == []
        assert tab.jobs.search.isChecked()
        assert saved_embedding(controller) == (CLOUD_EMBEDDER, "openai")

    def test_declining_to_go_back_keeps_search_in_the_cloud(
        self, tab: CloudTab, asked: Asked, controller: SettingsController
    ) -> None:
        tab.jobs.search.click()
        asked.answer = False
        tab.jobs.search.click()
        assert tab.jobs.search.isChecked()
        assert saved_embedding(controller) == (CLOUD_EMBEDDER, "openai")

    def test_the_provider_that_runs_search_cannot_be_removed(
        self, tab: CloudTab, messages: list[str], controller: SettingsController
    ) -> None:
        tab.jobs.search.click()
        tab.remove_buttons[0].click()  # confirm_remove would fail the test if it were asked
        assert messages[-1] == "Search uses OpenAI: switch Search back to this PC first"
        assert "openai" in controller.settings().cloud.providers

    def test_search_stays_ticked_after_a_redraw_from_disk(
        self, tab: CloudTab, controller: SettingsController
    ) -> None:
        tab.jobs.search.click()
        tab.refresh()
        assert tab.jobs.search.isChecked()
        assert tab.jobs.search_model.current_id() == CLOUD_EMBEDDER
        assert load_settings(controller.settings_path).embedding.is_cloud


# ------------------------------------------------------------------ the Models tab
class TestModelsTab:
    def test_the_search_row_shows_the_cloud_provider_and_model(
        self,
        qapp: QApplication,
        search: CloudSearchController,
        models: ModelsController,
    ) -> None:
        assert ROLE_EMBED not in models.places()
        search.apply(search.plan_enable("openai", CLOUD_EMBEDDER))
        place = models.places()[ROLE_EMBED]
        assert (place.cloud, place.provider, place.model) == (
            f"OpenAI / {CLOUD_EMBEDDER}",
            "OpenAI",
            CLOUD_EMBEDDER,
        )
        panel = ModelsPanel(models)
        load(qapp, panel)
        row = role_row(panel, ROLE_EMBED)
        assert panel.roles.item(row, PLACE_COLUMN).text() == "Cloud: OpenAI"
        assert panel.roles.item(row, CHOICE_COLUMN).text() == CLOUD_EMBEDDER
        assert panel.roles.item(row, NOTE_COLUMN).text() == "change it in Cloud & Privacy"
        assert panel.roles.cellWidget(row, CHOICE_COLUMN) is None  # no local embedder to choose

    def test_the_search_row_is_local_again_after_switching_back(
        self,
        qapp: QApplication,
        search: CloudSearchController,
        models: ModelsController,
    ) -> None:
        search.apply(search.plan_enable("openai", CLOUD_EMBEDDER))
        search.apply(search.plan_disable())
        assert ROLE_EMBED not in models.places()
        panel = ModelsPanel(models)
        load(qapp, panel)
        row = role_row(panel, ROLE_EMBED)
        assert panel.roles.item(row, PLACE_COLUMN).text() == "This PC"
        assert panel.roles.cellWidget(row, CHOICE_COLUMN) is not None

    def test_the_memory_line_says_search_is_in_the_cloud_and_nothing_swaps(
        self,
        qapp: QApplication,
        search: CloudSearchController,
        models: ModelsController,
    ) -> None:
        search.apply(search.plan_enable("openai", CLOUD_EMBEDDER))
        panel = ModelsPanel(models)
        load(qapp, panel)
        wait_for(qapp, lambda: panel.memory.text() != "")
        assert panel.memory.text().startswith("Search runs in the cloud; chat ")
        assert panel.memory.text().endswith("nothing to swap.")

    def test_the_manager_may_switch_to_a_cloud_provider(
        self, controller: SettingsController, models: ModelsController
    ) -> None:
        # Regression: the controller built its manager without ``cloud_providers``, so every
        # call with a provider was refused as "no cloud provider named ...".
        controller.add_provider("openai", "sk-1")
        assert models.embed_notice(CLOUD_EMBEDDER, "openai") is not None
        with pytest.raises(ModelChangeError, match="no cloud provider named 'nope'"):
            models.embed_notice(CLOUD_EMBEDDER, "nope")


class TestSettingsWindow:
    def test_the_models_tab_refreshes_when_shown_after_cloud_search_changes(
        self,
        qapp: QApplication,
        controller: SettingsController,
        models: ModelsController,
    ) -> None:
        controller.add_provider("openai", "sk-1")
        window = SettingsWindow(controller, models)  # builds its own Cloud tab, wired for Search
        window.open()
        window.tabs.setCurrentIndex(window._pages.index(window.cloud))
        asked: list[str] = []
        window.cloud._confirm_search = lambda message: asked.append(message) or True
        window.cloud.jobs.search.click()
        assert asked and window.cloud.jobs.search.isChecked()
        window.tabs.setCurrentIndex(window._pages.index(window.models))
        panel = window.models.panel
        wait_for(
            qapp,
            lambda: (
                panel.roles.rowCount() > 0
                and panel.roles.item(role_row(panel, ROLE_EMBED), PLACE_COLUMN).text()
                == "Cloud: OpenAI"
            ),
        )
        row = role_row(panel, ROLE_EMBED)
        assert panel.roles.item(row, PLACE_COLUMN).text() == "Cloud: OpenAI"
