"""Qt-free logic behind the Models tab and the health dashboard."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from localdoc_finder.core.health import HealthSnapshot, collect_health, format_health
from localdoc_finder.core.llm import LlmGateway
from localdoc_finder.core.models.catalog import ROLE_CHAT
from localdoc_finder.core.models.manager import ModelManager, ProgressCallback
from localdoc_finder.core.models.registry import (
    ANSWERING_ROLES,
    ModelRegistry,
    ReindexNotice,
    Report,
)
from localdoc_finder.core.models.residency import MemoryPlan, PlacementChoice
from localdoc_finder.core.models.starter import StarterPick, pick_starter
from localdoc_finder.core.providers.ollama import OllamaProvider
from localdoc_finder.core.settings import SettingsError
from localdoc_finder.core.settings_io import set_setting
from localdoc_finder.core.skills.base import SkillContext


@dataclass(frozen=True)
class JobPlace:
    """Where one job runs right now: on this PC, or at the cloud provider.

    ``cloud`` is ``Provider / model`` while requests for the job go to the cloud. ``policy`` is
    the routing choice (``local``, ``auto`` or ``cloud``); ``fallback`` says a failed cloud call
    is answered by the local model instead.
    """

    cloud: str | None = None
    policy: str = "local"
    fallback: bool = False

    @property
    def provider(self) -> str:
        return self.cloud.split(" / ", 1)[0] if self.cloud else ""

    @property
    def model(self) -> str:
        return self.cloud.split(" / ", 1)[-1] if self.cloud else ""


class ModelsController:
    def __init__(
        self,
        context_factory: Callable[[], SkillContext],
        settings_path: Path,
        on_changed: Callable[[], None] = lambda: None,
    ) -> None:
        self._factory = context_factory
        self._settings_path = settings_path
        self._on_changed = on_changed  # the app rebuilds its context from the new settings
        self._manager: ModelManager | None = None
        self._context: SkillContext | None = None

    @property
    def manager(self) -> ModelManager:
        """The manager for the current skill context.

        A settings change builds a new context; the tab must show (and change) the registry the
        popup uses now, not the one it started with.
        """
        ctx = self._factory()
        if self._manager is None or ctx is not self._context:
            provider = ctx.extras["provider"]
            registry = ctx.extras["models"]
            assert isinstance(provider, OllamaProvider)
            assert isinstance(registry, ModelRegistry)
            self._manager = ModelManager(
                registry, provider, ctx.state, self._settings_path, ctx.state.manifest_count
            )
            self._context = ctx
        return self._manager

    @property
    def registry(self) -> ModelRegistry:
        return self.manager.registry

    def report(self) -> Report:
        """Re-discover installed models and report roles, flags and recommendations."""
        self.registry.refresh()
        self.manager.drop_unsuitable_overrides()
        return self.registry.report()

    def places(self) -> dict[str, JobPlace]:
        """Where each answering job runs now; other jobs (search, reranking) always run here."""
        gateway = self._gateway()
        cloud = self._factory().settings.cloud
        places: dict[str, JobPlace] = {}
        for role in ANSWERING_ROLES:
            destination = gateway.cloud_destination(role) if gateway is not None else None
            places[role] = JobPlace(destination, cloud.policy(role), cloud.fallback_to_local)
        return places

    def health(self) -> HealthSnapshot:
        ctx = self._factory()
        provider = ctx.extras["provider"]
        assert isinstance(provider, OllamaProvider)
        return collect_health(
            ctx.state,
            ctx.store,
            self.registry,
            provider.loaded_models,
            budget_usd=ctx.settings.cloud.monthly_budget_usd,
        )

    def health_text(self) -> str:
        return format_health(self.health())

    def missing_chat_model(self) -> StarterPick | None:
        """The chat model Ask, Chat and Match need, if none is installed and one fits."""
        report = self.report()
        if report.resolutions[ROLE_CHAT].model is not None:
            return None
        starter = pick_starter(self.registry.catalog, report.hardware, (ROLE_CHAT,))
        return starter.pick_for(ROLE_CHAT)

    def pull(self, name: str, progress: ProgressCallback | None = None) -> None:
        self.manager.pull(name, progress)

    def set_override(self, role: str, model: str | None) -> None:
        self.manager.set_override(role, model)
        gateway = self._gateway()
        if gateway is not None:
            gateway.forget_placement()  # a bigger or smaller chat model changes what fits

    # ------------------------------------------------------------------ memory placement
    def _gateway(self) -> LlmGateway | None:
        gateway = self._factory().extras.get("llm")
        return gateway if isinstance(gateway, LlmGateway) else None

    def memory_plan(self) -> MemoryPlan | None:
        """Whether the embedder and the chat model stay loaded together, and why."""
        gateway = self._gateway()
        return gateway.memory_plan() if gateway is not None else None

    def placement_choice(self) -> PlacementChoice:
        return PlacementChoice(self._factory().settings.models.placement)

    def swap_notice(self) -> bool:
        return self._factory().settings.models.swap_notice

    def set_placement(self, choice: str) -> None:
        """Save how the two models share memory: ``auto``, ``keep_both``, ``embed_on_cpu``..."""
        try:
            chosen = PlacementChoice(choice)
        except ValueError as exc:
            raise SettingsError(f"unknown placement {choice!r}") from exc
        stored = None if chosen is PlacementChoice.AUTO else chosen.value  # the default: unset
        set_setting(self._settings_path, ["models", "placement"], stored)
        self._on_changed()

    def set_swap_notice(self, enabled: bool) -> None:
        set_setting(self._settings_path, ["models", "swap_notice"], None if enabled else False)
        self._on_changed()

    def embed_notice(self, model: str) -> ReindexNotice | None:
        return self.manager.embed_change_notice(model)

    def change_embedder(self, model: str) -> None:
        self.manager.change_embedder(model, confirmed=True)
