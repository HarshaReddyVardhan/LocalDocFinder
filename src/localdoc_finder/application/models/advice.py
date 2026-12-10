"""Advice about the installed models: the report, better-model recommendations and the cost of
switching the embedder. Read-only views over a ``ModelRegistry``; nothing here changes it."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from localdoc_finder.application.models.resolution import Resolution, canonical
from localdoc_finder.application.ports.providers import ModelInfo
from localdoc_finder.application.settings import embedding_identity
from localdoc_finder.domain.models.catalog import ROLE_EMBED, ROLES
from localdoc_finder.domain.models.hardware import Hardware

if TYPE_CHECKING:  # the registry delegates to this module, so it is imported for types only
    from localdoc_finder.application.models.registry import ModelRegistry

_SECONDS_PER_FILE = 0.5  # rough embedding throughput used for the re-index estimate

FLAG_OK = "ok"
FLAG_WARNING = "warning"
FLAG_UNUSED = "unused"
BETTER_OPTION = "better option available"


@dataclass(frozen=True)
class Flag:
    kind: str
    message: str


@dataclass(frozen=True)
class ModelRow:
    info: ModelInfo
    roles: tuple[str, ...]
    flags: tuple[Flag, ...]


@dataclass(frozen=True)
class Recommendation:
    role: str
    model: str
    reason: str

    @property
    def pull_command(self) -> str:
        return f"ollama pull {self.model}"


@dataclass(frozen=True)
class ReindexNotice:
    files: int
    estimated_seconds: float
    message: str


@dataclass(frozen=True)
class Report:
    hardware: Hardware
    resolutions: dict[str, Resolution]
    rows: list[ModelRow] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)
    candidates: dict[str, list[str]] = field(default_factory=dict)  # role -> models it may use


def recommendations(
    registry: "ModelRegistry", resolutions: Mapping[str, Resolution], hardware: Hardware
) -> list[Recommendation]:
    """For each role, the best catalog model that is not installed yet but would fit."""
    installed = {canonical(m.name) for m in registry.installed}
    budget = registry.memory_budget_mb(hardware)
    out: list[Recommendation] = []
    for role, resolution in resolutions.items():
        if role == ROLE_EMBED and registry.embed_provider is not None:
            continue  # search runs in the cloud: no local embedder to recommend
        prefs = registry.preferences(role)
        current = (
            prefs.index(resolution.model)
            if resolution.model in prefs
            else len(prefs)
            if resolution.model
            else len(prefs) + 1
        )
        for rank, name in enumerate(prefs):
            if rank >= current:
                break
            if canonical(name) in installed or not registry.model_fits(
                name, None, hardware, budget
            ):
                continue
            reason = (
                "pull it; re-index required (embeddings are model-specific)"
                if role == ROLE_EMBED
                else BETTER_OPTION
            )
            out.append(Recommendation(role, name, reason))
            break
    return out


def _flags(
    registry: "ModelRegistry", info: ModelInfo, used: bool, preferred: set[str]
) -> tuple[Flag, ...]:
    key = canonical(info.name)
    flags: list[Flag] = []
    warnings = registry.catalog.warnings
    warning = warnings.get(key) or warnings.get(info.name)
    if warning:
        flags.append(Flag(FLAG_WARNING, warning))
    if not used and key not in preferred:
        size = f"{(info.size_bytes or 0) / (1024**3):.1f} GB"
        flags.append(Flag(FLAG_UNUSED, f"{size}, unused; consider removing"))
    return tuple(flags) or (Flag(FLAG_OK, "ok"),)


def report(registry: "ModelRegistry", hardware: Hardware) -> Report:
    """Every installed model with the roles it serves and what to flag, plus recommendations."""
    resolutions = registry.resolve_all(hardware)
    selected: dict[str, list[str]] = {}
    for role, resolution in resolutions.items():
        cloud_search = role == ROLE_EMBED and registry.embed_provider is not None
        if resolution.model and not cloud_search:
            selected.setdefault(canonical(resolution.model), []).append(role)
    preferred = {canonical(n) for names in registry.catalog.roles.values() for n in names}
    rows: list[ModelRow] = []
    for info in registry.installed:
        roles = tuple(selected.get(canonical(info.name), ()))
        rows.append(ModelRow(info, roles, _flags(registry, info, bool(roles), preferred)))
    candidates = {role: registry.candidates(role) for role in ROLES}
    recs = recommendations(registry, resolutions, hardware)
    return Report(hardware, resolutions, rows, recs, candidates)


def reindex_notice(
    registry: "ModelRegistry", new_model: str, indexed_files: int, provider: str | None = None
) -> ReindexNotice | None:
    """What switching the pinned embedder costs; ``None`` if it is not a change.

    ``provider`` is the cloud provider that would run the new embedder (``None``: local).
    """
    current = registry.embed_identity
    wanted = embedding_identity(provider, new_model)
    if current is not None and canonical(current) == canonical(wanted):
        return None
    seconds = indexed_files * _SECONDS_PER_FILE
    target = new_model if provider is None else f"{new_model} (cloud: {provider})"
    sent = (
        ""
        if provider is None
        else f" Every indexed chunk and every query is sent to {provider} to be embedded "
        "(IDs masked, files under the never-send rules skipped) and billed per token."
    )
    return ReindexNotice(
        files=indexed_files,
        estimated_seconds=seconds,
        message=(
            f"Switching embedder to {target} requires re-indexing "
            f"~{indexed_files} files (about {seconds / 60:.0f} min). The whole index is "
            "rebuilt from the start: vectors from different embedders cannot be mixed, so "
            "the current index is deleted and search is incomplete until the rebuild "
            f"finishes (it runs while the PC is idle and plugged in).{sent}"
        ),
    )
