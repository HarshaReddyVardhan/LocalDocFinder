"""Composition root helpers: build the real collaborators from ``Settings``.

Front-ends (worker, watcher, CLI, app) call these instead of wiring objects themselves, so
tests can substitute any piece.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from localdoc_finder.application.doctypes.base import PROTOTYPE_TEXTS, build_prototypes
from localdoc_finder.application.documents import DocumentLoader
from localdoc_finder.application.extraction.base import ExtractContext, ExtractorSet
from localdoc_finder.application.llm.cloud import (
    CloudChatProvider,
    CloudConsent,
    CloudContext,
    CloudRouter,
)
from localdoc_finder.application.llm.gateway import LlmGateway
from localdoc_finder.application.models.registry import ModelRegistry
from localdoc_finder.application.ports.providers import Embedder
from localdoc_finder.application.ports.store import EMBEDDER_APPROVED_KEY, StateStore
from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.privacy.policy import DocTypeLookup, PrivacyFilter
from localdoc_finder.application.scope import ScopePolicy
from localdoc_finder.application.search.rerank import RERANKER_KEY
from localdoc_finder.application.settings import Settings
from localdoc_finder.application.skills.base import PLACEMENT_KEY, SkillContext
from localdoc_finder.domain.models.catalog import ROLE_RERANKER, load_catalog
from localdoc_finder.domain.models.residency import PlacementChoice
from localdoc_finder.domain.registry import Registry
from localdoc_finder.entrypoints.wiring import LOGS_DIRNAME as LOGS_DIRNAME  # noqa: PLC0414
from localdoc_finder.entrypoints.wiring import THUMBS_DIRNAME as THUMBS_DIRNAME  # noqa: PLC0414
from localdoc_finder.entrypoints.wiring import build_projects as build_projects  # noqa: PLC0414
from localdoc_finder.entrypoints.wiring import build_scope as build_scope  # noqa: PLC0414
from localdoc_finder.entrypoints.wiring import log_dir as log_dir  # noqa: PLC0414
from localdoc_finder.infrastructure.extractors.image import OllamaCaptioner
from localdoc_finder.infrastructure.extractors.ocr import WindowsOcr
from localdoc_finder.infrastructure.providers.cloud_embed import (
    CloudEmbedder,
    EmbeddingBackend,
    UnavailableBackend,
)
from localdoc_finder.infrastructure.providers.ollama import OllamaProvider
from localdoc_finder.infrastructure.providers.ollama_rerank import LogprobReranker, build_client
from localdoc_finder.infrastructure.secrets import KeyringStore, KeyStore, KeyStoreError
from localdoc_finder.infrastructure.store.lance import LanceStore
from localdoc_finder.infrastructure.windows.hardware import on_ac_power, probe_hardware

logger = logging.getLogger(__name__)

_PROTOTYPES_KEY = "doctype_prototypes"


def build_provider(settings: Settings) -> OllamaProvider:
    """The local Ollama provider: chat, captions and model discovery, whatever embeds search."""
    return OllamaProvider(settings.embedding, host=settings.ollama_host)


@dataclass(frozen=True)
class EmbedderParts:
    """What an embedder factory may need."""

    settings: Settings
    state: StateStore
    keys: KeyStore | None
    privacy: PrivacyFilter | None
    local: OllamaProvider | None


EmbedderFactory = Callable[[EmbedderParts], Embedder]
EMBEDDERS: Registry[EmbedderFactory] = Registry("embedder")
LOCAL_EMBEDDER = "local"
CLOUD_EMBEDDER = "cloud"
OFFLINE_EMBEDDER = "offline"


@EMBEDDERS.register(LOCAL_EMBEDDER)
def _local_embedder(parts: EmbedderParts) -> Embedder:
    return parts.local or build_provider(parts.settings)


def _cloud_embedder_over(parts: EmbedderParts, backend: EmbeddingBackend) -> CloudEmbedder:
    settings = parts.settings
    privacy = parts.privacy or PrivacyFilter(settings.privacy, build_scope(settings))
    same_index = parts.state.get_meta("model_id") == settings.embedding.identity
    recorded = parts.state.get_meta("dim") if same_index else None
    return CloudEmbedder(
        backend,
        settings.embedding,
        privacy,
        parts.state,
        settings.cloud.monthly_budget_usd,
        dim=int(recorded) if recorded else None,
    )


def _cloud_provider_name(settings: Settings) -> str:
    name = settings.embedding.provider
    assert name is not None  # the settings validator guarantees a configured provider
    return name


@EMBEDDERS.register(CLOUD_EMBEDDER)
def _cloud_embedder(parts: EmbedderParts) -> Embedder:
    """Text is masked before it leaves (``PrivacyFilter``) and every request is priced into the
    monthly ledger. A missing or unreadable key does not stop the app: searches fall back to
    keywords and indexing waits, with the reason in the error."""
    name = _cloud_provider_name(parts.settings)
    provider_settings = parts.settings.cloud.providers[name]
    backend: EmbeddingBackend
    try:
        key = (parts.keys or KeyringStore()).get(name)
    except KeyStoreError:
        logger.warning("embedder: cannot read the API key for %s", name, exc_info=True)
        key = None
    if key:
        from localdoc_finder.infrastructure.providers.openai_compat import (
            OpenAICompatibleProvider,
        )

        backend = OpenAICompatibleProvider(name, provider_settings, key)
    else:
        backend = UnavailableBackend(
            name,
            provider_settings.label or name,
            f"no API key stored for {name}; run: ldf keys set {name}",
        )
    return _cloud_embedder_over(parts, backend)


@EMBEDDERS.register(OFFLINE_EMBEDDER)
def _offline_embedder(parts: EmbedderParts) -> Embedder:
    """For a front-end that must send nothing (MCP) over an index built in the cloud: queries
    cannot be embedded, so retrieval is keyword-only. Nothing is sent, not even masked text."""
    name = _cloud_provider_name(parts.settings)
    backend = UnavailableBackend(
        name,
        name,
        "this front-end never sends anything to the cloud, so the search embedder is not used "
        "(keyword search only)",
    )
    return _cloud_embedder_over(parts, backend)


def build_embedder(
    settings: Settings,
    state: StateStore,
    keys: KeyStore | None = None,
    *,
    privacy: PrivacyFilter | None = None,
    local: OllamaProvider | None = None,
    allow_cloud: bool = True,
) -> Embedder:
    """The search embedder: the local Ollama provider, or a cloud one (``embedding.provider``).

    ``local`` is the process's Ollama provider, shared so a local embedder and the chat
    gateway see the same models; ``privacy`` the filter that masks text bound for the cloud.
    ``allow_cloud=False`` (MCP) never sends a query: a cloud-built index is searched by keyword.
    """
    kind = LOCAL_EMBEDDER
    if settings.embedding.is_cloud:
        kind = CLOUD_EMBEDDER if allow_cloud else OFFLINE_EMBEDDER
    return EMBEDDERS.get(kind)(EmbedderParts(settings, state, keys, privacy, local))


def build_extractors(
    settings: Settings,
    scope: ScopePolicy,
    provider: OllamaProvider | None = None,
    embedder: Embedder | None = None,
) -> ExtractorSet:
    """Extractors wired with Windows OCR and, when enabled, the vision captioner.

    The captioner frees the embedder's VRAM before the vision model loads (a no-op for a cloud
    embedder, which holds none).
    """
    captioner = None
    if settings.images.enable_captions and provider is not None:
        free_gpu = (embedder or provider).unload_embedder
        captioner = OllamaCaptioner(
            provider.client, settings.images.caption_model, free_gpu=free_gpu
        )
    ctx = ExtractContext(
        scope=scope,
        scope_settings=settings.scope,
        chunking=settings.chunking,
        images=settings.images,
        ocr=WindowsOcr(settings.images.ocr_max_dimension),
        captioner=captioner,
        thumbs_dir=settings.storage.data_dir / THUMBS_DIRNAME,
    )
    return ExtractorSet(ctx)


def open_store(settings: Settings, state: StateStore, embedder: Embedder) -> LanceStore:
    """Open the vector store, probing the embedding dimension only when the embedder changed."""
    model = settings.embedding.identity
    stored_model, stored_dim = state.get_meta("model_id"), state.get_meta("dim")
    dim = int(stored_dim) if stored_model == model and stored_dim else embedder.dim
    approved = state.get_meta(EMBEDDER_APPROVED_KEY) == model  # a confirmed embedder change
    store = LanceStore(
        settings.storage.data_dir,
        state,
        model,
        dim,
        vector_index_min_rows=settings.search.vector_index_min_rows,
        allow_wipe=approved,
    )
    if approved:
        state.delete_meta(EMBEDDER_APPROVED_KEY)  # one rebuild per confirmation
    return store


def open_read_only_store(settings: Settings, state: StateStore) -> LanceStore:
    """Store for searching: opens whatever tables exist, never creates or wipes anything."""
    return LanceStore(settings.storage.data_dir, state, settings.embedding.identity, dim=None)


def load_prototypes(state: StateStore, embedder: Embedder) -> dict[str, np.ndarray]:
    """Doctype prototype vectors, cached per embedder so they are embedded once."""
    model = embedder.identity
    cached = state.get_meta(_PROTOTYPES_KEY)
    if cached:
        data = json.loads(cached)
        if data.get("model") == model and set(data["vectors"]) == set(PROTOTYPE_TEXTS):
            return {k: np.asarray(v, dtype=np.float32) for k, v in data["vectors"].items()}
    prototypes = build_prototypes(lambda texts: embedder.embed(texts, kind="doc"))
    state.set_meta(
        _PROTOTYPES_KEY,
        json.dumps({"model": model, "vectors": {k: v.tolist() for k, v in prototypes.items()}}),
    )
    return prototypes


def build_model_registry(
    settings: Settings, state: StateStore, provider: OllamaProvider
) -> ModelRegistry:
    return ModelRegistry(
        load_catalog(settings.storage.data_dir),
        [provider],
        state,
        hardware_probe=probe_hardware,
        overrides=settings.models.overrides,
        pinned_embed=settings.embedding.model,
        embed_provider=settings.embedding.provider,
        resident_vram_mb=provider.resident_vram_mb,
    )


def build_cloud(
    settings: Settings,
    state: StateStore,
    scope: ScopePolicy,
    registry: ModelRegistry,
    keys: KeyStore | None = None,
    *,
    doc_types: DocTypeLookup | None = None,
    consent: CloudConsent | None = None,
) -> CloudContext:
    """Cloud wiring. With no provider configured (the default) nothing can leave the machine.

    ``consent`` lets the app keep one consent object across context rebuilds, so a "don't ask
    again this session" survives a settings change (it still ends when the app restarts)."""
    privacy = PrivacyFilter(settings.privacy, scope, doc_types)
    consent = consent or CloudConsent()
    provider: CloudChatProvider | None = None
    active = settings.cloud.active
    if active and active in settings.cloud.providers:
        try:
            key = (keys or KeyringStore()).get(active)
        except KeyStoreError:
            logger.warning("cloud: cannot read the API key for %s", active, exc_info=True)
            key = None
        if key:
            from localdoc_finder.infrastructure.providers.openai_compat import (
                OpenAICompatibleProvider,
            )

            inner = OpenAICompatibleProvider(active, settings.cloud.providers[active], key)
            provider = CloudChatProvider(inner, privacy, state, settings.cloud, consent)
        else:
            logger.info("cloud: no API key stored for %s; staying local", active)
    router = CloudRouter(settings.cloud, provider, registry, registry.runs_locally)
    return CloudContext(privacy, consent, router, provider)


def build_reranker(settings: Settings, registry: ModelRegistry) -> LogprobReranker | None:
    """The local reranker, when ``search.rerank`` is on and a model for the role is installed."""
    if not settings.search.rerank:
        return None
    # Unreachable providers are skipped inside refresh (a quick connect failure), never raised.
    registry.refresh_if_stale(settings.models.refresh_seconds)
    model = registry.resolve(ROLE_RERANKER).model
    if model is None:
        logger.info("rerank: no model installed for the reranker role; keeping retrieval order")
        return None
    budget = settings.search.rerank_timeout_seconds
    client = build_client(settings.ollama_host, budget)
    return LogprobReranker(client, model, budget_seconds=budget)


def build_skill_context(
    settings: Settings,
    state: StateStore,
    fullscreen: Callable[[], bool] = lambda: False,
    keys: KeyStore | None = None,
    *,
    owner: str = "app",
    allow_cloud: bool = True,
    consent: CloudConsent | None = None,
) -> SkillContext:
    """Context for read-side skills (search, ask, ...): read-only store, local provider.

    ``owner`` names this process in the chat lock; ``allow_cloud=False`` keeps every model call
    on the local machine (used by front-ends whose caller is not the user, such as MCP).
    """
    provider = build_provider(settings)
    power = PowerGate(settings.power, probe=on_ac_power)
    power.update()
    registry = build_model_registry(settings, state, provider)
    gateway = LlmGateway(
        settings.chat,
        registry,
        provider,
        state,
        power,
        fullscreen=fullscreen,
        owner=owner,
        refresh_seconds=settings.models.refresh_seconds,
    )
    gateway.placement_choice = PlacementChoice(settings.models.placement)
    gateway.swap_notice = settings.models.swap_notice
    gateway.runs_locally = registry.runs_locally
    store = open_read_only_store(settings, state)
    scope = build_scope(settings)
    cloud = build_cloud(
        settings, state, scope, registry, keys, doc_types=store.doc_types_for, consent=consent
    )
    embedder = build_embedder(
        settings, state, keys, privacy=cloud.privacy, local=provider, allow_cloud=allow_cloud
    )
    if allow_cloud:
        gateway.router = cloud.router
    if settings.privacy.mask_ids_locally:
        gateway.local_filter = cloud.privacy.mask_ids
    cache: list[ExtractorSet] = []

    def extractors() -> ExtractorSet:  # built on first use: OCR setup is not free
        if not cache:
            cache.append(build_extractors(settings, scope, provider, embedder))
        return cache[0]

    extras: dict[str, Any] = {
        "provider": provider,
        "embedder": embedder,
        "models": registry,
        "llm": gateway,
        PLACEMENT_KEY: gateway.placement,
        "scope": scope,
        "privacy": cloud.privacy,
        "cloud": cloud,
        "documents": DocumentLoader(store, scope, extractors),
    }
    reranker = build_reranker(settings, registry)
    if reranker is not None:
        extras[RERANKER_KEY] = reranker
    return SkillContext(
        settings=settings, state=state, store=store, embedder=embedder, power=power, extras=extras
    )
