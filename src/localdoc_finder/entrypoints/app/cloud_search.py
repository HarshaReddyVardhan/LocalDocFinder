"""Qt-free decisions for "Use <provider> for Search" in Settings -> Cloud & Privacy.

Search is the one job that rebuilds the index when it moves, so every switch is planned here
first (what is sent, what is rebuilt) and only applied once the user has confirmed it.
"""

from dataclasses import dataclass

from localdoc_finder.application.settings import SettingsError
from localdoc_finder.domain.cloud_presets import preset_for
from localdoc_finder.entrypoints.app.models_controller import ModelsController
from localdoc_finder.entrypoints.app.settings_controller import CloudModel, SettingsController

SENT_TEXT = (
    "The text of every indexed document (ID numbers masked; never-send files excluded) is sent "
    "to {provider} to build the index; every search query is sent too. Search needs the "
    "internet; offline it finds keyword matches only."
)
LOCAL_TEXT = "Search will run on this PC with {model} again; nothing is sent to the cloud for it."
NO_EMBED_TEXT = "{provider} has no embedding models"
NO_LOCAL_MODEL = "install a local embedding model first (Models & Health)"
NO_MODEL_CHOSEN = "choose an embedding model first"
ALREADY_TEXT = "Search already uses that model"


@dataclass(frozen=True)
class SearchState:
    """How one provider relates to Search right now."""

    supported: bool  # the service has an embeddings endpoint
    enabled: bool  # Search runs at this provider
    model: str  # the embedder in use when enabled, else the provider's suggested one ("" if none)


@dataclass(frozen=True)
class SearchPlan:
    """A switch of the embedder, ready to confirm: what to tell the user, then what to apply."""

    model: str
    provider: str | None  # None: this PC
    message: str


class CloudSearchController:
    def __init__(self, settings: SettingsController, models: ModelsController) -> None:
        self._settings = settings
        self._models = models

    def label(self, provider: str) -> str:
        cfg = self._settings.settings().cloud.providers.get(provider)
        return (cfg.label if cfg is not None else "") or provider

    def state(self, provider: str) -> SearchState:
        settings = self._settings.settings()
        cfg = settings.cloud.providers.get(provider)
        if cfg is None:
            return SearchState(False, False, "")
        preset = preset_for(cfg.preset)
        enabled = settings.embedding.provider == provider
        suggested = next(iter(preset.embedding_prices), "")
        model = settings.embedding.model if enabled else suggested
        return SearchState(preset.embeddings, enabled, model)

    def no_embedding_text(self, provider: str) -> str:
        return NO_EMBED_TEXT.format(provider=self.label(provider))

    def list_models(self, provider: str) -> list[CloudModel]:
        """The provider's embedding models, by id only (the picker shows no chat-style price
        line). Reaches the network: call off the UI thread."""
        return [CloudModel(m.id) for m in self._settings.list_embedding_models(provider)]

    # ------------------------------------------------------------------ to the cloud
    def plan_enable(self, provider: str, model: str) -> SearchPlan:
        """The switch to ``model`` at ``provider`` (or a change of its model while it is on)."""
        model = model.strip()
        if not self.state(provider).supported:
            raise SettingsError(self.no_embedding_text(provider))
        if not model:
            raise SettingsError(NO_MODEL_CHOSEN)
        notice = self._models.embed_notice(model, provider)
        if notice is None:
            raise SettingsError(ALREADY_TEXT)
        message = f"{notice.message}\n\n{SENT_TEXT.format(provider=self.label(provider))}"
        return SearchPlan(model, provider, message)

    # ------------------------------------------------------------------ back to this PC
    def plan_disable(self) -> SearchPlan:
        """Back to the local embedder the registry would pick; refused if none is installed."""
        model = self._models.local_embedder()
        if not model:
            raise SettingsError(NO_LOCAL_MODEL)
        notice = self._models.embed_notice(model, None)
        if notice is None:
            raise SettingsError(ALREADY_TEXT)
        return SearchPlan(model, None, f"{notice.message}\n\n{LOCAL_TEXT.format(model=model)}")

    def apply(self, plan: SearchPlan) -> None:
        """Switch the embedder; the index is rebuilt by the worker when the PC is idle."""
        self._models.change_embedder(plan.model, plan.provider)
