"""Changing models from the app: pull, per-role overrides, and the guarded embedder switch.

The embedder is pinned because vectors from different models cannot be mixed: switching it
needs an explicit confirmation, rewrites ``settings.toml`` and schedules a full re-scan so the
worker rebuilds the index with the new model.
"""

import logging
from collections.abc import Callable, Collection
from pathlib import Path

from localdoc_finder.application.models.advice import ReindexNotice
from localdoc_finder.application.models.registry import ModelRegistry
from localdoc_finder.application.ports.providers import LocalModelServer, PullProgress
from localdoc_finder.application.ports.settings import SettingsWriter
from localdoc_finder.application.ports.store import EMBEDDER_APPROVED_KEY, StateStore
from localdoc_finder.application.settings import embedding_identity
from localdoc_finder.domain.errors import LdfError
from localdoc_finder.domain.models.catalog import ROLE_EMBED, ROLES

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[PullProgress], None]


class ModelChangeError(LdfError, RuntimeError):
    """A requested model change is not allowed (unknown role, missing confirmation)."""


class ModelManager:
    def __init__(
        self,
        registry: ModelRegistry,
        provider: LocalModelServer,
        state: StateStore,
        settings_path: Path,
        indexed_files: Callable[[], int] = lambda: 0,
        *,
        settings_writer: SettingsWriter,
        cloud_providers: Callable[[], Collection[str]] = lambda: (),
    ) -> None:
        self._registry = registry
        self._provider = provider
        self._state = state
        self._settings_path = settings_path
        self._writer = settings_writer
        self._indexed_files = indexed_files
        self._cloud_providers = cloud_providers  # keys of ``cloud.providers`` that may embed

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    def pull(self, name: str, progress: ProgressCallback | None = None) -> None:
        """Download ``name`` (the "better option available" one-click pull)."""
        for step in self._provider.pull(name):
            if progress is not None:
                progress(step)
        self._registry.refresh()

    def set_override(self, role: str, model: str | None) -> None:
        """Pin ``role`` to ``model`` (or clear the override). The embed role is not overridable."""
        if role not in ROLES:
            raise ModelChangeError(f"unknown role {role!r}")
        if role == ROLE_EMBED:
            raise ModelChangeError("change the embedder with change_embedder (it needs a re-index)")
        if model and not self._registry.suits(role, model):
            raise ModelChangeError(f"{model} cannot serve {role}")
        self._writer.set_setting(self._settings_path, ["models", "overrides", role], model)
        self._registry.set_override(role, model)

    def drop_unsuitable_overrides(self) -> list[str]:
        """Clear saved overrides an installed model cannot serve (an embedder saved as the chat
        model by an older version); returns the roles cleared. The resolver already skips them,
        but a stale entry keeps showing in Settings and in ``settings.toml``."""
        dropped = [
            role
            for role, model in self._registry.overrides.items()
            if role in ROLES and role != ROLE_EMBED and not self._registry.suits(role, model)
        ]
        for role in dropped:
            logger.info("dropped unsuitable override", extra={"role": role})
            self._writer.set_setting(self._settings_path, ["models", "overrides", role], None)
            self._registry.set_override(role, None)
        return dropped

    def embed_change_notice(
        self, new_model: str, provider: str | None = None
    ) -> ReindexNotice | None:
        """What switching the embedder costs; ``None`` if it is already the pinned one.

        ``provider`` names the cloud provider that would run it (``None``: local Ollama).
        """
        self._check_provider(provider)
        return self._registry.reindex_notice(new_model, self._indexed_files(), provider)

    def _check_provider(self, provider: str | None) -> None:
        if provider is not None and provider not in self._cloud_providers():
            raise ModelChangeError(
                f"no cloud provider named {provider!r}; add it first (ldf cloud add)"
            )

    def change_embedder(
        self, new_model: str, confirmed: bool = False, provider: str | None = None
    ) -> ReindexNotice | None:
        """Switch the embedder after explicit confirmation; returns the notice that was shown.

        Works in every direction: local to cloud, cloud to local, or between cloud providers
        (the index records the provider with the model, so each is a different embedder).
        """
        notice = self.embed_change_notice(new_model, provider)
        if notice is None:
            return None
        if not confirmed:
            raise ModelChangeError(notice.message + " Confirm to continue.")
        # The provider still holds the old model; left loaded it sits beside the new one in VRAM.
        self._provider.unload_embedder()
        self._writer.set_settings(  # one atomic write: model and provider are only valid together
            self._settings_path,
            [(["embedding", "model"], new_model), (["embedding", "provider"], provider)],
        )
        self._registry.set_pinned_embed(new_model, provider)
        identity = embedding_identity(provider, new_model)
        self._state.set_meta(EMBEDDER_APPROVED_KEY, identity)  # the only way the index is wiped
        # The worker wipes the old vectors on its next run; a due reconcile re-queues every file.
        self._state.set_meta("last_reconcile", "0")
        logger.info("embedder changed", extra={"model": new_model, "provider": provider})
        return notice
