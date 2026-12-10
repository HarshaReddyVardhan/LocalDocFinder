"""Model registry: discovery, role resolution and memory fit.

Features ask for a *role* (``chat``, ``embed``, ``caption`` ...), never a model name. The
resolver picks the best installed model for the role that fits free VRAM; the user can
override any role. The ``embed`` role is pinned because vectors from different models cannot
be mixed: changing it needs an explicit re-index.
"""

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from localdoc_finder.application.models import advice
from localdoc_finder.application.models.advice import Recommendation, ReindexNotice, Report
from localdoc_finder.application.models.resolution import Resolution, canonical
from localdoc_finder.application.ports.providers import (
    CAP_COMPLETION,
    CAP_EMBEDDING,
    CAP_VISION,
    ModelInfo,
    ProviderError,
)
from localdoc_finder.application.ports.store import StateStore
from localdoc_finder.application.settings import embedding_identity
from localdoc_finder.domain.models.catalog import (
    ROLE_CAPTION,
    ROLE_CHAT,
    ROLE_CODE_CHAT,
    ROLE_EMBED,
    ROLES,
    Catalog,
)
from localdoc_finder.domain.models.fit import budget_mb, fits
from localdoc_finder.domain.models.hardware import Hardware
from localdoc_finder.domain.models.residency import (
    MemoryPlan,
    PlacementChoice,
    local_chat_fits,
    plan_memory,
)

logger = logging.getLogger(__name__)

_MB = 1024 * 1024
_SIZE_TO_VRAM = 1.15  # resident size is a little over the file size once the KV cache exists
_REFRESHED_KEY = "models_refreshed_at"
_RETRY_AFTER_FAILURE = 30.0  # seconds before an unreachable provider is asked again
# Roles that answer the user while the embedder serves searches. Captions and summaries run
# during indexing and are never routed to the cloud, so they are not limited here.
ANSWERING_ROLES = frozenset({ROLE_CHAT, ROLE_CODE_CHAT})


class Discoverable(Protocol):
    name: str

    def list_models(self) -> list[ModelInfo]: ...


class ModelRegistry:
    def __init__(
        self,
        catalog: Catalog,
        providers: Sequence[Discoverable],
        state: StateStore | None = None,
        *,
        hardware_probe: Callable[[], Hardware],
        overrides: Mapping[str, str] | None = None,
        pinned_embed: str | None = None,
        embed_provider: str | None = None,
        clock: Callable[[], float] = time.time,
        resident_vram_mb: Callable[[], int] = lambda: 0,
    ) -> None:
        self._catalog = catalog
        self._resident_vram_mb = resident_vram_mb
        self._providers = list(providers)
        self._state = state
        self._probe = hardware_probe
        self._overrides = dict(overrides or {})
        self._pinned_embed = pinned_embed
        self._embed_provider = embed_provider  # a cloud provider key; ``None``: local Ollama
        self._clock = clock
        self._installed: list[ModelInfo] = []
        self._retry_after = 0.0  # no automatic refresh before this time (a provider was down)

    @property
    def catalog(self) -> Catalog:
        return self._catalog

    # ------------------------------------------------------------------ discovery
    def refresh(self) -> list[ModelInfo]:
        """Re-discover models from every provider. An unreachable provider is skipped."""
        found: list[ModelInfo] = []
        self._retry_after = 0.0  # set again below if a provider is still unreachable
        for provider in self._providers:
            try:
                models = provider.list_models()
            except ProviderError:
                logger.warning("models: cannot list models from %s", provider.name)
                self._retry_after = self._clock() + _RETRY_AFTER_FAILURE
                continue
            found.extend(models)
            if self._state is not None:
                self._state.replace_models(
                    provider.name,
                    [
                        {
                            "name": m.name,
                            "size_bytes": m.size_bytes,
                            "parameter_size": m.parameter_size,
                            "quantization": m.quantization,
                            "context_length": m.context_length,
                            "capabilities": sorted(m.capabilities),
                        }
                        for m in models
                    ],
                )
        self._installed = found
        if self._state is not None:
            self._state.set_meta(_REFRESHED_KEY, str(self._clock()))
        return found

    def refresh_if_stale(self, max_age_seconds: float = 3600) -> bool:
        """Refresh when the last discovery is older than ``max_age_seconds``.

        When a provider could not be reached, the next attempt waits ``_RETRY_AFTER_FAILURE``:
        otherwise every request made while Ollama is down would try (and wait) again.
        """
        now = self._clock()
        if now < self._retry_after:
            return False
        last = self._state.get_meta(_REFRESHED_KEY) if self._state else None
        if last is not None and now - float(last) < max_age_seconds and self._installed:
            return False
        self.refresh()
        return True

    @property
    def overrides(self) -> dict[str, str]:
        """The user's role overrides (a copy)."""
        return dict(self._overrides)

    def set_override(self, role: str, model: str | None) -> None:
        """Apply a user's role override immediately (the settings file is written separately)."""
        if model:
            self._overrides[role] = model
        else:
            self._overrides.pop(role, None)

    def set_pinned_embed(self, model: str, provider: str | None = None) -> None:
        self._pinned_embed = model
        self._embed_provider = provider

    @property
    def embed_provider(self) -> str | None:
        """The cloud provider that runs search, or ``None`` when Ollama runs it locally."""
        return self._embed_provider

    @property
    def embed_identity(self) -> str | None:
        """What the index records as its model (``embedding_identity``); ``None`` if unpinned."""
        if self._pinned_embed is None:
            return None
        return embedding_identity(self._embed_provider, self._pinned_embed)

    def preferences(self, role: str) -> list[str]:
        """The catalog's best-first model names for ``role``."""
        return self._catalog.preferences(role)

    @property
    def installed(self) -> list[ModelInfo]:
        return list(self._installed)

    def _lookup(self) -> dict[str, ModelInfo]:
        return {canonical(m.name): m for m in self._installed}

    # ------------------------------------------------------------------ resolving
    def _needs_mb(self, info: ModelInfo) -> int | None:
        known = self._catalog.vram_mb(info.name) or self._catalog.vram_mb(canonical(info.name))
        if known is not None:
            return known
        if info.size_bytes:
            return int(info.size_bytes / _MB * _SIZE_TO_VRAM)
        return None

    def memory_budget_mb(self, hardware: Hardware) -> int:
        """Memory a model may use: what is free plus what our own loaded models give back.

        Models Ollama already holds are unloaded or reused before the next one loads, so counting
        them against the free figure would reject the very model that is resident now.
        """
        budget = budget_mb(hardware)
        if not hardware.has_gpu:
            return budget
        return min(budget + self._resident_vram_mb(), hardware.vram_total_mb)

    def model_fits(
        self, name: str, info: ModelInfo | None, hardware: Hardware, budget: int
    ) -> bool:
        """Whether the catalog model ``name`` fits ``budget`` MB on this hardware."""
        needed = self._catalog.vram_mb(name)
        if needed is None and info is not None:
            needed = self._needs_mb(info)
        return fits(self._catalog.entry(name), needed, hardware, budget)

    @staticmethod
    def _suits_role(role: str, info: ModelInfo) -> bool:
        caps = info.capabilities
        if not caps:
            return True  # capabilities unknown; do not exclude
        if role == ROLE_EMBED:
            return CAP_EMBEDDING in caps
        if role == ROLE_CAPTION:
            return CAP_VISION in caps
        return CAP_COMPLETION in caps and CAP_EMBEDDING not in caps

    def suits(self, role: str, model: str) -> bool:
        """Whether ``model`` can do ``role``'s job; a model that is not installed is not judged."""
        info = self._lookup().get(canonical(model))
        return info is None or self._suits_role(role, info)

    def candidates(self, role: str) -> list[str]:
        """Installed models that can do ``role``'s job (what an override may choose from)."""
        return [m.name for m in self._installed if self._suits_role(role, m)]

    def resolve(self, role: str, hardware: Hardware | None = None) -> Resolution:
        """Best installed model for ``role`` that fits; ``model`` is ``None`` if nothing does."""
        if role not in ROLES:
            raise ValueError(f"unknown role {role!r}")
        hw = hardware or self._probe()
        installed = self._lookup()

        if role == ROLE_EMBED and self._embed_provider is not None:
            # Cloud search: nothing to look for among the installed Ollama models.
            return Resolution(role, self._pinned_embed, f"cloud: {self._embed_provider}")
        pinned = self._pinned_embed if role == ROLE_EMBED else None
        chosen = pinned or self._overrides.get(role)
        if not chosen:
            return self._automatic(role, hw, installed)
        info = installed.get(canonical(chosen))
        if info is None:
            return Resolution(role, None, f"{chosen} is configured but not installed")
        if pinned or self._suits_role(role, info):
            return Resolution(role, info.name, "pinned" if pinned else "override")
        # An embedding model cannot chat (Ollama answers 400): ignore the override, not fail.
        auto = self._automatic(role, hw, installed)
        return Resolution(role, auto.model, f"{chosen} cannot serve {role}; {auto.reason}")

    def best_local_embedder(self, hardware: Hardware | None = None) -> str | None:
        """The installed embedding model Ollama would run for search, whatever is pinned now.

        Used to go back to this PC from a cloud embedder; ``None`` when no installed model fits.
        """
        hw = hardware or self._probe()
        return self._automatic(ROLE_EMBED, hw, self._lookup()).model

    def _automatic(self, role: str, hw: Hardware, installed: Mapping[str, ModelInfo]) -> Resolution:
        """The catalog's first choice that is installed and fits, else the best capable model."""
        budget = self.memory_budget_mb(hw)
        for name in self._catalog.preferences(role):
            info = installed.get(canonical(name))
            if info is not None and self.model_fits(name, info, hw, budget):
                return Resolution(role, info.name, "preferred")

        fallbacks = [
            m
            for m in self._installed
            if self._suits_role(role, m)
            and canonical(m.name) not in self._catalog.warnings
            and m.name not in self._catalog.preferences(role)
            and self.model_fits(m.name, m, hw, budget)
        ]
        if fallbacks:
            best = max(fallbacks, key=lambda m: m.size_bytes or 0)
            return Resolution(role, best.name, "fallback: best installed model with the capability")
        return Resolution(role, None, "no installed model fits")

    def size_mb(self, model: str | None) -> int | None:
        """Memory ``model`` takes once loaded: the catalog's figure, else its file size plus room
        for the KV cache; ``None`` when it is unknown or not installed."""
        if not model:
            return None
        known = self._catalog.vram_mb(model) or self._catalog.vram_mb(canonical(model))
        if known is not None:
            return known
        info = self._lookup().get(canonical(model))
        return self._needs_mb(info) if info is not None else None

    def memory_plan(
        self,
        *,
        chat_local: bool = True,
        choice: PlacementChoice = PlacementChoice.AUTO,
        hardware: Hardware | None = None,
    ) -> MemoryPlan:
        """Whether the embedder and the chat model can stay loaded together on this machine."""
        hw = hardware or self._probe()
        embed = self.resolve(ROLE_EMBED, hw).model
        chat = self.resolve(ROLE_CHAT, hw).model if chat_local else None
        return plan_memory(
            hw,
            self._embed_mb(embed),
            self.size_mb(chat),
            chat_local=chat_local,
            choice=choice,
            embed_model=embed,
            chat_model=chat,
            embed_cloud=self._embed_provider is not None,
        )

    def _embed_mb(self, embed_model: str | None) -> int | None:
        """Memory the embedder holds here: none for a cloud embedder, however its model is named."""
        return 0 if self._embed_provider is not None else self.size_mb(embed_model)

    def runs_locally(self, role: str, hardware: Hardware | None = None) -> bool:
        """Whether ``role`` may answer on this machine: its model fits beside the embedder with
        ``MIN_FREE_BESIDE_MODELS_MB`` to spare. Only the roles that answer the user are limited;
        with no model for the role at all, the usual "pull a model" error says so instead."""
        if role not in ANSWERING_ROLES:
            return True
        hw = hardware or self._probe()
        model = self.resolve(role, hw).model or self.resolve(ROLE_CHAT, hw).model
        if model is None:
            return True
        embed = self.resolve(ROLE_EMBED, hw).model
        return local_chat_fits(hw, self._embed_mb(embed), self.size_mb(model))

    def resolve_all(self, hardware: Hardware | None = None) -> dict[str, Resolution]:
        hw = hardware or self._probe()
        return {role: self.resolve(role, hw) for role in ROLES}

    # ------------------------------------------------------------------ advice (see ``advice``)
    def recommendations(
        self, resolutions: Mapping[str, Resolution], hardware: Hardware
    ) -> list[Recommendation]:
        return advice.recommendations(self, resolutions, hardware)

    def report(self, hardware: Hardware | None = None) -> Report:
        return advice.report(self, hardware or self._probe())

    def reindex_notice(
        self, new_model: str, indexed_files: int, provider: str | None = None
    ) -> ReindexNotice | None:
        return advice.reindex_notice(self, new_model, indexed_files, provider)
