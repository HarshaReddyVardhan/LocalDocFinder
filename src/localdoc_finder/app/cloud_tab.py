"""Settings -> Cloud & Privacy: add providers, set keys, choose models, privacy and budget."""

from collections.abc import Callable

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from localdoc_finder.app.cloud_jobs_box import JobsBox
from localdoc_finder.app.cloud_model_picker import ModelPicker
from localdoc_finder.app.cloud_provider_dialog import (
    ModelsJob,
    ModelsResult,
    ModelsSignals,
    run_add_provider_dialog,
)
from localdoc_finder.app.cloud_routing_box import RoutingBox
from localdoc_finder.app.cloud_search import CloudSearchController, SearchPlan
from localdoc_finder.app.settings_controller import CloudModel, SettingsController
from localdoc_finder.app.settings_tabs import SettingsTab, ask_secret
from localdoc_finder.app.theme import scheme_in_use, section_title, style_check_boxes
from localdoc_finder.core.models.catalog import ROLE_CHAT, ROLE_MATCH_SCORER
from localdoc_finder.core.settings import CloudProviderSettings, SettingsError

DEFAULT_BUDGET_USD = 10.0
NO_PROVIDER_TEXT = "No cloud provider is configured; everything stays local."
SEARCH_CHANGED_TEXT = "Search changed: the index is rebuilt when the PC is idle and plugged in"


def confirm_remove_dialog(label: str) -> bool:
    answer = QMessageBox.question(
        None,
        "Remove provider",
        f"Remove {label} and its stored API key?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    return answer == QMessageBox.StandardButton.Yes


def confirm_search_dialog(message: str) -> bool:
    answer = QMessageBox.question(
        None,
        "Change how Search works?",
        message + "\n\nContinue?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


class CloudTab(SettingsTab):
    def __init__(
        self,
        controller: SettingsController,
        ask_key: Callable[[str], str | None] = ask_secret,
        add_dialog: Callable[
            [SettingsController, QWidget | None], str | None
        ] = run_add_provider_dialog,
        confirm_remove: Callable[[str], bool] = confirm_remove_dialog,
        pool: QThreadPool | None = None,
        *,
        search: CloudSearchController | None = None,
        confirm_search: Callable[[str], bool] = confirm_search_dialog,
    ) -> None:
        super().__init__(controller)
        self._ask_key = ask_key
        self._add_dialog = add_dialog
        self._confirm_remove = confirm_remove
        self._search = search  # None where the embedder cannot be switched (the setup wizard)
        self._confirm_search = confirm_search
        self._pool = pool or QThreadPool.globalInstance()
        self._signals = ModelsSignals()
        self._signals.done.connect(self._models_listed)
        self._embed_signals = ModelsSignals()
        self._embed_signals.done.connect(self._embed_listed)
        self._models: dict[str, list[CloudModel]] = {}  # per provider, from the last listing
        self._embed_models: dict[str, list[CloudModel]] = {}  # embedding models, per provider
        self._embed_for: str | None = None  # the provider whose model the search picker shows
        self._embed_loading: str | None = None
        self._loading: str | None = None
        self._active: str | None = None

        self.providers = QVBoxLayout()
        self.key_labels: list[QLabel] = []
        self.key_buttons: list[QPushButton] = []
        self.remove_buttons: list[QPushButton] = []
        self.active_radios: dict[str, QRadioButton] = {}
        self._radio_group = QButtonGroup(self)
        self.add_provider = QPushButton("+ Add provider…")
        self._build_models_box()
        self._build_privacy_box()

        add_row = QHBoxLayout()
        add_row.addWidget(self.add_provider)
        add_row.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addWidget(section_title("Cloud providers"))
        layout.addLayout(self.providers)
        layout.addLayout(add_row)
        layout.addWidget(self.models_box)
        layout.addWidget(self.privacy_box)
        layout.addStretch(1)
        self.refresh()
        self._connect()

    def _build_privacy_box(self) -> None:
        self.redact = QCheckBox("Hide my name, email and phone from cloud models")
        self.mask_local = QCheckBox("Also mask ID numbers for local models")
        self.limit = QCheckBox("Limit monthly cloud spend")
        self.budget = QDoubleSpinBox()
        self.budget.setPrefix("$ ")
        self.budget.setRange(1.0, 100000.0)
        budget_row = QHBoxLayout()
        budget_row.addWidget(self.limit)
        budget_row.addWidget(self.budget)
        budget_row.addStretch(1)
        self.privacy_box = QWidget()
        privacy = QVBoxLayout(self.privacy_box)
        privacy.setContentsMargins(0, 0, 0, 0)
        privacy.addWidget(section_title("Privacy"))
        privacy.addWidget(self.redact)
        privacy.addWidget(self.mask_local)
        privacy.addLayout(budget_row)

    def _connect(self) -> None:
        self.redact.clicked.connect(lambda on: self._save(self._controller.set_redact_personal, on))
        self.mask_local.clicked.connect(
            lambda on: self._save(self._controller.set_mask_ids_locally, on)
        )
        self.limit.clicked.connect(lambda _on: self._save_budget())
        self.budget.editingFinished.connect(self._save_budget)
        self.add_provider.clicked.connect(self._add)
        self.refresh_models.clicked.connect(lambda: self.load_models(force=True))
        self.more_routing.toggled.connect(self._show_more_routing)
        self.jobs.job_toggled.connect(self._job)
        self.jobs.search_toggled.connect(self._search_toggled)
        self.jobs.search_model_chosen.connect(self._search_model_chosen)
        self.routing.routing_changed.connect(self._route)
        self.routing.fallback_changed.connect(
            lambda on: self._save(self._controller.set_fallback_to_local, on)
        )
        self.routing.forget_clicked.connect(
            lambda: self._guard(self._controller.forget_cloud_consent, "will ask before sending")
        )
        for role, picker in self._pickers():
            picker.chosen.connect(lambda model, r=role: self._choose_model(r, model))
            picker.star_toggled.connect(self._star)
            picker.price_entered.connect(self._set_price)

    def _build_models_box(self) -> None:
        self.models_title = section_title("")
        self.jobs = JobsBox()
        self.chat_picker = ModelPicker("Ask & Chat model")
        self.match_picker = ModelPicker("Match model", "Same as Ask & Chat")
        self.refresh_models = QPushButton("Refresh list")
        self.models_status = QLabel("")
        self.models_status.setWordWrap(True)
        self.models_box = QWidget()
        models = QVBoxLayout(self.models_box)
        models.setContentsMargins(0, 0, 0, 0)
        models.addWidget(self.models_title)
        models.addWidget(self.jobs)
        models.addWidget(self.chat_picker)
        models.addWidget(self.match_picker)
        refresh_row = QHBoxLayout()
        refresh_row.addWidget(self.refresh_models)
        refresh_row.addWidget(self.models_status, 1)
        models.addLayout(refresh_row)
        self.more_routing = QToolButton()  # the checkboxes above are the simple path
        self.more_routing.setText("More routing options")
        self.more_routing.setCheckable(True)
        self.more_routing.setAutoRaise(True)
        self.more_routing.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.more_routing.setArrowType(Qt.ArrowType.RightArrow)
        self.routing = RoutingBox()
        self.routing.setVisible(False)
        models.addWidget(self.more_routing)
        models.addWidget(self.routing)

    def _pickers(self) -> tuple[tuple[str, ModelPicker], tuple[str, ModelPicker]]:
        return (ROLE_CHAT, self.chat_picker), (ROLE_MATCH_SCORER, self.match_picker)

    # ------------------------------------------------------------------ drawing
    def refresh(self) -> None:
        settings = self._controller.settings()
        self.redact.setChecked(settings.privacy.redact_personal)
        self.mask_local.setChecked(settings.privacy.mask_ids_locally)
        limit = settings.cloud.monthly_budget_usd
        self.limit.setChecked(limit is not None)
        self.budget.setValue(limit if limit is not None else DEFAULT_BUDGET_USD)
        self.budget.setEnabled(limit is not None)
        self._fill_providers()
        self._fill_models()

    def _fill_providers(self) -> None:
        while self.providers.count():
            item = self.providers.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        for radio in self._radio_group.buttons():
            self._radio_group.removeButton(radio)
        self.key_labels, self.key_buttons, self.remove_buttons = [], [], []
        self.active_radios = {}
        statuses = self._controller.key_statuses()
        self._active = next((s.provider for s in statuses if s.active), None)
        if not statuses:
            self.providers.addWidget(QLabel(NO_PROVIDER_TEXT))
        for status in statuses:
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            label = QLabel(f"{status.label}: {'key stored' if status.has_key else 'no key'}")
            radio = QRadioButton("Active")
            radio.setChecked(status.active)
            set_key = QPushButton("Set key…")
            remove = QPushButton("Remove")
            self._radio_group.addButton(radio)
            self.key_labels.append(label)
            self.key_buttons.append(set_key)
            self.remove_buttons.append(remove)
            self.active_radios[status.provider] = radio
            radio.clicked.connect(lambda _c=False, name=status.provider: self._activate(name))
            set_key.clicked.connect(lambda _c=False, name=status.provider: self._set_key(name))
            remove.clicked.connect(
                lambda _c=False, name=status.provider, text=status.label: self._remove(name, text)
            )
            for widget in (label, radio, set_key, remove):
                line.addWidget(widget, 1 if widget is label else 0)
            style_check_boxes(row, scheme_in_use())  # radios made after the window was styled
            self.providers.addWidget(row)

    def _active_settings(self) -> CloudProviderSettings | None:
        if self._active is None:
            return None
        return self._controller.settings().cloud.providers.get(self._active)

    def _fill_models(self) -> None:
        provider = self._active_settings()
        self.models_box.setVisible(provider is not None)
        if provider is None:
            return
        shown = provider.label or self._active or ""
        self.models_title.setText(f"Models for {shown}")
        self.jobs.set_provider(shown)
        self._fill_routing()
        self._fill_search()
        for role, picker in self._pickers():
            picker.set_current(provider.models.get(role, ""))
        self._fill_lists()
        if not self.models_status.text():
            has_models = bool(self._models.get(self._active or ""))
            self.models_status.setText(
                "" if has_models else "Press Refresh list to see the models."
            )

    def _fill_routing(self) -> None:
        """Show the saved routing in the checkboxes and in the combos beneath them."""
        provider = self._active_settings()
        if provider is None:
            return
        cloud = self._controller.settings().cloud
        chat, match = cloud.policy(ROLE_CHAT), cloud.policy(ROLE_MATCH_SCORER)
        self.jobs.set_policies(chat, match)
        self.routing.set_policies(chat, match, provider.models.get(ROLE_CHAT, ""))
        self.routing.set_fallback(cloud.fallback_to_local)

    def _fill_search(self) -> None:
        """Search: ticked while this provider embeds; its model picker keeps what the user chose
        until the saved embedder says otherwise."""
        name = self._active
        if name is None:
            return
        if self._search is None:
            self.jobs.set_search(supported=False, enabled=False, offered=False)
            return
        state = self._search.state(name)
        self.jobs.set_search(
            supported=state.supported,
            enabled=state.enabled,
            unsupported_tip=self._search.no_embedding_text(name),
        )
        picker = self.jobs.search_model
        picker.set_models(self._embed_models.get(name, []), ())
        if state.enabled or self._embed_for != name or not picker.current_id():
            picker.set_current(state.model)
        self._embed_for = name

    def _show_more_routing(self, shown: bool) -> None:
        self.routing.setVisible(shown)
        self.more_routing.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)

    def _fill_lists(self) -> None:
        """Put the listed models and favourites in the pickers, keeping what is in their boxes."""
        provider = self._active_settings()
        if provider is None:
            return
        models = self._models.get(self._active or "", [])
        for _role, picker in self._pickers():
            picker.set_models(models, provider.favorites)
        self._update_price_rows()

    def _update_price_rows(self) -> None:
        """Ask for a price only when the budget is on and the model's cost is not known."""
        provider = self._active_settings()
        budget_on = self.limit.isChecked()
        for _role, picker in self._pickers():
            model = picker.current_id()
            unknown = provider is not None and model and not self._priced(provider, model)
            picker.show_price_entry(budget_on and bool(unknown))

    def _priced(self, provider: CloudProviderSettings, model: str) -> bool:
        if model in provider.pricing:
            return True
        return any(
            m.id == model and m.price is not None for m in self._models.get(self._active or "", [])
        )

    # ------------------------------------------------------------------ model listing
    def showEvent(self, event: object) -> None:  # noqa: N802
        super().showEvent(event)  # type: ignore[arg-type]
        self.load_models()  # once per provider; the Refresh button forces a new look

    def load_models(self, *, force: bool = False) -> None:
        """List the active provider's models in the background (nothing is sent but the key)."""
        self._load_embedding_models(force=force)
        name = self._active
        if name is None or self._loading is not None:
            return
        if not force and name in self._models:
            return
        if not any(s.has_key for s in self._controller.key_statuses() if s.provider == name):
            self.models_status.setText("Set the API key to list the models.")
            return
        self._loading = name
        self.refresh_models.setEnabled(False)
        self.models_status.setText("Loading models…")
        job = ModelsJob(name, lambda: self._controller.list_cloud_models(name), self._signals)
        self._pool.start(job)

    def _models_listed(self, result: ModelsResult) -> None:
        self._loading = None
        self.refresh_models.setEnabled(True)
        if result.error:
            self.models_status.setText(result.error)
            self.message.emit(result.error)
            return
        self._models[result.owner] = result.models
        self.models_status.setText(f"{len(result.models)} models")
        if result.owner == self._active:
            self._fill_lists()
        else:  # the user switched provider meanwhile: list the one now active
            self.load_models()

    def _load_embedding_models(self, *, force: bool) -> None:
        """List the embedding models in the background, for providers that can embed."""
        name = self._active
        if name is None or self._search is None or self._embed_loading is not None:
            return
        if not self._search.state(name).supported or (not force and name in self._embed_models):
            return
        if not any(s.has_key for s in self._controller.key_statuses() if s.provider == name):
            return  # the chat listing already says the key is missing
        search = self._search
        self._embed_loading = name
        self._pool.start(ModelsJob(name, lambda: search.list_models(name), self._embed_signals))

    def _embed_listed(self, result: ModelsResult) -> None:
        self._embed_loading = None
        if result.error:
            self.message.emit(f"embedding models: {result.error}")
        else:
            self._embed_models[result.owner] = result.models
        if result.owner == self._active:
            self._fill_search()
        else:  # the user switched provider meanwhile: list the one now active
            self._load_embedding_models(force=False)

    # ------------------------------------------------------------------ actions
    def _forget_listings(self, name: str) -> None:
        self._models.pop(name, None)
        self._embed_models.pop(name, None)

    def _add(self) -> None:
        name = self._add_dialog(self._controller, self)
        if name is None:
            return
        self._forget_listings(name)
        self.message.emit("provider added")
        self.refresh()
        self.load_models()

    def _set_key(self, provider: str) -> None:
        key = self._ask_key(provider)
        if key and self._guard(lambda: self._controller.set_key(provider, key), "key saved"):
            self._forget_listings(provider)
            self._fill_providers()
            self.load_models()

    def _remove(self, name: str, label: str) -> None:
        if (blocked := self._controller.removal_blocker(name)) is not None:
            self.message.emit(blocked)  # say so before asking "are you sure?"
            return
        if self._confirm_remove(label) and self._guard(
            lambda: self._controller.remove_provider(name), "provider removed"
        ):
            self._forget_listings(name)
            self.refresh()

    def _activate(self, name: str) -> None:
        if self._guard(lambda: self._controller.set_active_provider(name)):
            self.models_status.setText("")
            self.refresh()
            self.load_models()
        else:
            self.refresh()

    def _choose_model(self, role: str, model: str) -> None:
        name = self._active
        if name is None:
            return
        self._guard(lambda: self._controller.set_cloud_model(name, role, model), "model saved")
        self._update_price_rows()

    def _route(self, role: str, policy: str) -> None:
        self._guard(lambda: self._controller.set_cloud_routing(role, policy), "routing saved")
        self._fill_routing()  # the checkboxes follow the combos (and both undo a failed save)

    def _job(self, role: str, in_cloud: bool) -> None:
        self._guard(lambda: self._controller.set_cloud_job(role, in_cloud), "routing saved")
        self._fill_routing()  # the combos follow the checkbox

    # ------------------------------------------------------------------ search in the cloud
    def _search_toggled(self, on: bool) -> None:
        name = self._active
        if name is None or self._search is None:
            return
        if on:
            self._switch_search(lambda: self._search_plan_enable(name))
        else:
            self._switch_search(self._search_plan_disable)

    def _search_model_chosen(self, model: str) -> None:
        """A new model for Search: only a change of embedder when the provider runs Search now."""
        name = self._active
        if name is None or self._search is None:
            return
        if self._search.state(name).enabled:
            self._switch_search(lambda: self._search_plan_enable(name, model))

    def _search_plan_enable(self, name: str, model: str | None = None) -> SearchPlan:
        assert self._search is not None
        return self._search.plan_enable(name, model or self.jobs.search_model.current_id())

    def _search_plan_disable(self) -> SearchPlan:
        assert self._search is not None
        return self._search.plan_disable()

    def _switch_search(self, plan: Callable[[], SearchPlan]) -> None:
        """Plan the switch, ask, then apply; whatever happens, redraw from the saved settings."""
        search = self._search
        if search is None:
            return
        try:
            chosen = plan()
        except (SettingsError, OSError, RuntimeError) as exc:
            self.message.emit(str(exc))
        else:
            if self._confirm_search(chosen.message):
                self._guard(lambda: search.apply(chosen), SEARCH_CHANGED_TEXT)
        self._fill_search()

    def _star(self, model: str) -> None:
        name = self._active
        if name is not None and self._guard(lambda: self._controller.toggle_favorite(name, model)):
            self._fill_lists()

    def _set_price(self, model: str, inp: float, out: float) -> None:
        name = self._active
        if name is not None and self._guard(
            lambda: self._controller.set_model_price(name, model, inp, out), "price saved"
        ):
            self._update_price_rows()

    def _save(self, setter: Callable[[bool], None], value: bool) -> None:
        self._guard(lambda: setter(value), "saved")

    def _save_budget(self) -> None:
        self.budget.setEnabled(self.limit.isChecked())
        value = self.budget.value() if self.limit.isChecked() else None
        self._guard(lambda: self._controller.set_monthly_budget(value), "budget saved")
        self._update_price_rows()
