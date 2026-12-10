"""Typed, versioned application settings.

Precedence (highest first): environment variables (``LDF_`` prefix, ``__`` for nesting),
a local ``.env`` file, ``settings.toml``, built-in defaults. The TOML file carries a
``schema_version`` and is migrated forward before validation, so old files keep working.
"""

import os
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from localdoc_finder.core.data_migration import migrate_legacy_data, rename_data_dir
from localdoc_finder.domain.cloud_presets import PRESETS
from localdoc_finder.domain.errors import LdfError
from localdoc_finder.domain.file_kinds import PRESET_KINDS, FileKind
from localdoc_finder.domain.model_names import model_family, same_model
from localdoc_finder.domain.models.catalog import ROLE_CHAT, ROLE_CODE_CHAT

SCHEMA_VERSION = 8
APP_DIR_NAME = "LocalDocFinder"  # the Velopack install folder; uninstall deletes all of it
DATA_DIR_NAME = "LocalDocFinderData"  # a sibling, so uninstalling never takes the index with it
# Names from before the app was called LocalDoc Finder; their data is moved on first start.
OLD_NAME_DATA_DIR_NAME = "VectorEmbedData"
OLD_NAME_INSTALL_DIR_NAME = "VectorEmbed"  # releases before 0.1 kept data in here
SETTINGS_FILENAME = "settings.toml"

RawSettings = dict[str, Any]
Migration = Callable[[RawSettings], RawSettings]


def _keep_optional_features_on(raw: RawSettings) -> RawSettings:
    """v1 -> v2: installs from before features were optional got a chat model, so keep them on."""
    features = dict.fromkeys(("ask", "chat"), True)  # the optional features of that time
    return {**raw, "features": {**features, **raw.get("features", {})}}


def _drop_document_exts(raw: RawSettings) -> RawSettings:
    """v2 -> v3: the "documents" list became the kinds in ``scope.kind_exts``."""
    scope = raw.get("scope", {})
    if "document_exts" not in scope:
        return raw
    return {**raw, "scope": {k: v for k, v in scope.items() if k != "document_exts"}}


def _prefixes_to_profiles(raw: RawSettings) -> RawSettings:
    """v3 -> v4: ``embedding.prefixes`` became ``embedding.profiles`` (prefixes plus a floor)."""
    embedding = raw.get("embedding", {})
    if "prefixes" not in embedding:
        return raw
    renamed = {("profiles" if k == "prefixes" else k): v for k, v in embedding.items()}
    return {**raw, "embedding": renamed}


_RANK_FUSION_KEYS = ("rrf_k", "filename_boost", "filename_exact_boost")


def _drop_rank_fusion_keys(raw: RawSettings) -> RawSettings:
    """v4 -> v5: rank fusion and its multiplicative boosts gave way to relevance scores."""
    search = raw.get("search", {})
    if not any(key in search for key in _RANK_FUSION_KEYS):
        return raw
    return {**raw, "search": {k: v for k, v in search.items() if k not in _RANK_FUSION_KEYS}}


def _drop_match(raw: RawSettings) -> RawSettings:
    """v5 -> v6: Match is gone (Compare's "Resume vs job description" starter replaced it).

    Its ``[match]`` section and ``features.match`` switch are dropped silently, never an error,
    so a settings file written by an older release still loads.
    """
    out = {k: v for k, v in raw.items() if k != "match"}
    features = out.get("features")
    if isinstance(features, dict) and "match" in features:
        out["features"] = {k: v for k, v in features.items() if k != "match"}
    return out


_RETIRED_ROLE = "match_scorer"  # the model role Match used


def _without_retired_role(table: object) -> object:
    if isinstance(table, dict) and _RETIRED_ROLE in table:
        return {k: v for k, v in table.items() if k != _RETIRED_ROLE}
    return table


def _drop_match_role(raw: RawSettings) -> RawSettings:
    """v6 -> v7: the ``match_scorer`` role is gone; its routing choice, its model per cloud
    provider and its local model override are dropped silently."""
    out = dict(raw)
    models = out.get("models")
    if isinstance(models, dict) and "overrides" in models:
        out["models"] = {**models, "overrides": _without_retired_role(models["overrides"])}
    cloud = out.get("cloud")
    if isinstance(cloud, dict):
        cloud = dict(cloud)
        if "routing" in cloud:
            cloud["routing"] = _without_retired_role(cloud["routing"])
        providers = cloud.get("providers")
        if isinstance(providers, dict):
            cloud["providers"] = {
                name: _provider_without_retired_role(entry) for name, entry in providers.items()
            }
        out["cloud"] = cloud
    return out


def _provider_without_retired_role(entry: object) -> object:
    if isinstance(entry, dict) and "models" in entry:
        return {**entry, "models": _without_retired_role(entry["models"])}
    return entry


def _fold_ask_into_chat(raw: RawSettings) -> RawSettings:
    """v7 -> v8: Ask is part of Chat. Whoever had either on keeps Chat on; ``ask`` is dropped."""
    features = raw.get("features")
    if not isinstance(features, dict) or "ask" not in features:
        return raw
    chat = bool(features.get("chat")) or bool(features["ask"])
    kept = {k: v for k, v in features.items() if k != "ask"}
    return {**raw, "features": {**kept, "chat": chat}}


# Maps "from version" -> function producing the next version's layout.
MIGRATIONS: dict[int, Migration] = {
    1: _keep_optional_features_on,
    2: _drop_document_exts,
    3: _prefixes_to_profiles,
    4: _drop_rank_fusion_keys,
    5: _drop_match,
    6: _drop_match_role,
    7: _fold_ask_into_chat,
}


class SettingsError(LdfError, ValueError):
    """Raised when settings cannot be read, migrated or validated."""


def default_data_dir() -> Path:
    """Where the index, queue and logs live; under LOCALAPPDATA, a directory scope never indexes."""
    new = _local_base() / DATA_DIR_NAME
    old = old_name_data_dir()
    # Until the old folder could be renamed (an old copy still had it open) keep using it.
    return old if old.is_dir() and not new.exists() else new


def old_name_data_dir() -> Path:
    """The data folder of releases published under the old name, Vector Embed."""
    return _local_base() / OLD_NAME_DATA_DIR_NAME


def legacy_data_dir() -> Path:
    """Where releases before the data/install split kept their data (the install folder)."""
    return _local_base() / OLD_NAME_INSTALL_DIR_NAME


def _local_base() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    return Path(base) if base else Path.home()


class _Section(BaseModel):
    """Base for settings sections: immutable, and unknown keys are errors (typo protection)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- scope
_CODE_KIND_EXTS = frozenset(
    {
        ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".rs", ".go", ".dart", ".java", ".cs", ".kt",
        ".kts", ".scala", ".swift", ".gradle", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
        ".vue", ".svelte", ".php", ".rb", ".lua", ".r", ".sh", ".bash", ".ps1", ".bat", ".cmd",
        ".ipynb", ".html", ".htm", ".css", ".scss", ".sass", ".less",
    }
)  # fmt: skip


class ScopeSettings(_Section):
    """What is indexed. Rule order is documented in ``localdoc_finder.core.scope``."""

    # "entire_pc": every fixed drive (the system drive: only the user's own folders) plus any
    # extra ``roots``. "chosen": only ``roots``. Either way, system folders are never indexed
    # (core.protection).
    coverage: Literal["entire_pc", "chosen"] = "entire_pc"
    # A preset of file kinds (core.file_kinds.PRESET_KINDS), or "custom" for ``custom_kinds``.
    file_types: Literal["documents", "everything", "custom"] = "documents"
    custom_kinds: frozenset[FileKind] = PRESET_KINDS["documents"]
    roots: tuple[str, ...] = ()  # extra folders/drives ("entire_pc") or the only ones ("chosen")
    # What each kind covers. Every extension here needs an extractor (see ``text_exts`` etc.).
    kind_exts: dict[FileKind, frozenset[str]] = {
        FileKind.DOCUMENTS: frozenset({".pdf", ".docx", ".pptx", ".rtf"}),
        FileKind.NOTES: frozenset({".txt", ".md", ".markdown", ".mdc", ".tex"}),
        FileKind.IMAGES: frozenset(
            {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".svg"}
        ),
        FileKind.CODE: _CODE_KIND_EXTS,
        FileKind.DATA: frozenset(
            {".json", ".yaml", ".yml", ".toml", ".xml", ".ini", ".cfg", ".sql", ".csv", ".tsv"}
        ),
    }

    def enabled_kinds(self) -> frozenset[FileKind]:
        """The kinds of file indexed under the current choice."""
        return self.custom_kinds if self.file_types == "custom" else PRESET_KINDS[self.file_types]

    @model_validator(mode="before")
    @classmethod
    def _roots_imply_a_choice(cls, data: Any) -> Any:  # noqa: ANN401  # raw input
        """Folders listed without a coverage mean the user chose them (older settings files)."""
        if isinstance(data, dict) and data.get("roots") and "coverage" not in data:
            return {**data, "coverage": "chosen"}
        return data

    @model_validator(mode="after")
    def _a_choice_needs_folders(self) -> "ScopeSettings":
        if self.coverage == "chosen" and not self.roots:
            raise ValueError("coverage is 'chosen' but no folders are listed in roots")
        if self.file_types == "custom" and not self.custom_kinds:
            raise ValueError("file_types is 'custom' but no kinds are listed in custom_kinds")
        return self

    blocked_dirs: frozenset[str] = frozenset(
        {
            # system and program directories
            "windows", "$recycle.bin", "system volume information", "recovery",
            "program files", "program files (x86)", "programdata", "appdata",
            "windows.old", "perflogs", "inetpub", "intel", "msocache", "onedrivetemp",
            "documents and settings", "drivers", "$windows.~bt", "$windows.~ws",
            # installed games and Python packages (a whole drive may hold them)
            "steamapps", "site-packages", "dist-packages",
            # build output, package caches, virtualenvs, tool state
            "node_modules", ".git", "target", "dist", "build", "out", "bin", "obj",
            "venv", ".venv", "env", ".env", "__pycache__", ".pytest_cache", ".mypy_cache",
            ".ruff_cache", ".idea", ".vscode", ".next", ".nuxt", ".cache", "vendor", "pkg",
        }
    )  # fmt: skip

    project_markers: frozenset[str] = frozenset(
        {".git", "package.json", "pyproject.toml", "Cargo.toml", "go.mod", "pom.xml"}
    )
    project_marker_globs: tuple[str, ...] = ("*.sln",)

    # Hidden dir (fnmatch, lowercase) -> include globs relative to it. Exempt from the
    # hidden-directory rule only: the secrets denylist and blocked dirs are still checked first.
    ai_note_dirs: dict[str, tuple[str, ...]] = {
        ".claude": ("**/*.md",),
        ".cursor": ("rules/**", "*.md", "*.mdc"),
        ".github": ("copilot-instructions.md", "instructions/**/*.md", "prompts/**"),
        ".gemini": ("**/*.md",),
        ".codex": ("**/*.md",),
        ".continue": ("**/*.md", "rules/**"),
        ".windsurf": ("**/*.md", "rules/**"),
        ".kiro": ("**/*.md",),
        ".aider*": ("**/*.md",),
    }
    ai_excluded_subdirs: frozenset[str] = frozenset(
        {"plugins", "shell-snapshots", "todos", "statsig", "ide", "cache"}
    )
    # Session transcripts are large, noisy and may contain pasted secrets.
    index_ai_transcripts: bool = False
    ai_transcript_glob: str = "projects/**/*.jsonl"
    agent_rule_files: frozenset[str] = frozenset(
        {"claude.md", "agents.md", "gemini.md", ".cursorrules", ".windsurfrules"}
    )

    # Secrets denylist: evaluated first, on every path, without exceptions.
    secret_name_patterns: tuple[str, ...] = (
        ".env", ".env.*", "*.pem", "*.key", "*.pfx", "*.p12", "id_rsa*", "id_ed25519*",
        "*credential*", ".npmrc", ".pypirc", "*.kdbx",
        "client_secret*.json", "*service-account*.json", "*serviceaccount*.json",
        "*adminsdk*.json", "token.json", "*.ppk", "id_dsa*", "id_ecdsa*", ".netrc", "_netrc",
        "*.jks", "*.keystore", ".htpasswd", "secrets.json", "secrets.yaml", "secrets.yml",
        "secrets.toml",
    )  # fmt: skip
    secret_name_exceptions: frozenset[str] = frozenset(
        {".env.example", ".env.sample", ".env.template"}
    )
    # Slash-separated globs over the lowercase full path.
    secret_path_globs: tuple[str, ...] = ("**/.claude/settings*.json",)

    noise_name_patterns: tuple[str, ...] = (
        "*.min.js", "*.min.css", "*.map", "*.lock", "package-lock.json", "pnpm-lock.yaml",
        "yarn.lock", "npm-shrinkwrap.json", "go.sum", "composer.lock", "gemfile.lock",
        "poetry.lock", "uv.lock", "pipfile.lock", ".aider*history*", ".aider.tags.cache*",
    )  # fmt: skip

    # Extension-less or dot-prefixed files that are still plain text (lowercase).
    text_filenames: frozenset[str] = frozenset(
        {
            "dockerfile", "makefile", "readme", "license", "licence", "copying", ".gitignore",
            ".gitattributes", ".dockerignore", ".editorconfig", ".env.example", ".env.sample",
            ".env.template", ".cursorrules", ".windsurfrules",
        }
    )  # fmt: skip
    text_exts: frozenset[str] = frozenset(
        {
            ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".rs", ".go", ".dart", ".java", ".cs",
            ".kt", ".kts", ".scala", ".swift", ".gradle", ".py", ".ts", ".tsx", ".js", ".jsx",
            ".mjs", ".cjs", ".vue", ".svelte", ".php", ".rb", ".lua", ".r", ".sh", ".bash",
            ".ps1", ".bat", ".cmd", ".html", ".htm", ".css", ".scss", ".sass", ".less", ".svg",
            ".sql", ".json", ".yaml", ".yml", ".toml", ".xml", ".ini", ".cfg", ".ipynb", ".md",
            ".mdc", ".markdown", ".txt", ".tex", ".csv", ".tsv",
        }
    )  # fmt: skip
    # Parsed into function/class chunks with tree-sitter; others are chunked by lines/paragraphs.
    code_exts: frozenset[str] = frozenset(
        {
            ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".rs", ".go", ".dart", ".java", ".cs",
            ".kt", ".kts", ".scala", ".swift", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs",
            ".cjs", ".php", ".rb", ".lua", ".r", ".sh", ".bash", ".ps1",
        }
    )  # fmt: skip
    # Machine-written / data-ish formats: skipped above ``ChunkingSettings.max_data_file_kb``.
    data_exts: frozenset[str] = frozenset(
        {".json", ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".sql", ".html", ".htm",
         ".css", ".scss", ".sass", ".less", ".csv", ".tsv"}
    )  # fmt: skip
    doc_exts: frozenset[str] = frozenset({".pdf", ".docx", ".pptx", ".rtf"})
    image_exts: frozenset[str] = frozenset(
        {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
    )

    max_text_size_mb: float = Field(default=15, gt=0)
    max_doc_size_mb: float = Field(default=200, gt=0)  # scanned PDFs are large
    max_image_size_mb: float = Field(default=100, gt=0)

    # Generated-file heuristics, applied by extractors once content is read.
    max_avg_line_length: int = Field(default=300, gt=0)
    generated_markers: tuple[str, ...] = (
        "@generated",
        "auto-generated",
        "autogenerated",
        "do not edit",
    )


# --------------------------------------------------------------------------- power / idle
class PowerSettings(_Section):
    """Hard power rules: indexing only on AC; chat on battery is opt-in."""

    require_ac_power: bool = True
    ac_settle_seconds: int = Field(default=120, ge=0)
    poll_seconds: int = Field(default=30, gt=0)
    search_on_battery: bool = True
    search_cpu_on_battery: bool = True  # embed the query with num_gpu=0 when unplugged
    chat_on_battery: bool = False


class IdleSettings(_Section):
    """Idle gate evaluated before every indexing batch."""

    cpu_percent: float = Field(default=15, ge=0, le=100)
    cpu_seconds: int = Field(default=60, gt=0)
    no_input_seconds: int = Field(default=60, ge=0)
    gpu_max_util_percent: float = Field(default=20, ge=0, le=100)
    # Checked before every batch while the embedder is loaded; utilisation is not, because the
    # worker's own embedding work would trip it.
    min_free_vram_mb: int = Field(default=300, ge=0)
    worker_yield_input_seconds: int = Field(default=3, ge=0)  # running worker yields on user input
    file_debounce_seconds: int = Field(default=30, ge=0)
    reconcile_interval_hours: float = Field(default=6, gt=0)


# --------------------------------------------------------------------------- models
class EmbeddingProfile(_Section):
    """How one embedding model family is used.

    Queries and indexed chunks are embedded with different task prefixes. ``min_similarity`` is
    the cosine similarity below which a vector-only match is probably unrelated; every model
    has its own scale, so the floor is measured per family with ``ldf eval --calibrate``.
    """

    query: str = ""
    document: str = ""
    min_similarity: float = Field(default=0.0, ge=0.0, le=1.0)


_QWEN3_QUERY_PREFIX = (
    "Instruct: Given a search query, retrieve relevant code and text passages "
    "that answer the query\nQuery: "
)
# Keyed by family (any tag) or by a full name (that tag only, checked first). The floors sit just
# above the best match of queries nothing in the eval corpus answers, and below nearly every
# true hit (ldf eval --calibrate, October 2026).
DEFAULT_EMBEDDING_PROFILES: dict[str, EmbeddingProfile] = {
    "qwen3-embedding": EmbeddingProfile(query=_QWEN3_QUERY_PREFIX, min_similarity=0.50),
    "bge-m3": EmbeddingProfile(min_similarity=0.53),
    "nomic-embed-text": EmbeddingProfile(
        query="search_query: ", document="search_document: ", min_similarity=0.60
    ),
    "mxbai-embed-large": EmbeddingProfile(
        query="Represent this sentence for searching relevant passages: ", min_similarity=0.54
    ),
    "embeddinggemma": EmbeddingProfile(
        query="task: search result | query: ",
        document="title: none | text: ",
        min_similarity=0.30,
    ),
}


def embedding_identity(provider: str | None, model: str) -> str:
    """What identifies an index's vectors: the model name for local Ollama (so an index built
    before cloud embedders existed stays valid), ``"<provider>:<model>"`` for a cloud one."""
    return model if provider is None else f"{provider}:{model}"


class EmbeddingSettings(_Section):
    """Embedding model. Ollama silently truncates to ``num_ctx``, so always pass it."""

    model: str = "qwen3-embedding:0.6b"
    # ``None`` runs the model on local Ollama; otherwise a key of ``cloud.providers`` whose
    # OpenAI-compatible endpoint embeds the text (masked first; see ``CloudEmbedder``).
    provider: str | None = None
    dim: int = Field(default=1024, gt=0)
    num_ctx: int = Field(default=8192, gt=0)
    batch_size: int = Field(default=32, gt=0)
    keep_alive: str = "5m"
    # CPU-only embedding: threads Ollama may use. 0 = half the physical cores, so indexing leaves
    # the PC usable while the first index builds.
    cpu_threads: int = Field(default=0, ge=0)
    # Merged over the defaults, so a settings file can tune one family without losing the rest.
    profiles: dict[str, EmbeddingProfile] = Field(
        default_factory=lambda: dict(DEFAULT_EMBEDDING_PROFILES)
    )

    @field_validator("provider", mode="after")
    @classmethod
    def _blank_is_local(cls, value: str | None) -> str | None:
        """An empty ``LDF_EMBEDDING__PROVIDER=`` line means local, not a provider called ''."""
        return (value or "").strip() or None

    @field_validator("profiles", mode="after")
    @classmethod
    def _over_defaults(cls, value: dict[str, EmbeddingProfile]) -> dict[str, EmbeddingProfile]:
        return {**DEFAULT_EMBEDDING_PROFILES, **value}

    @property
    def is_cloud(self) -> bool:
        return self.provider is not None

    @property
    def identity(self) -> str:
        """The index identity of this embedder (see ``embedding_identity``)."""
        return embedding_identity(self.provider, self.model)

    def profile_for(self, model: str | None = None) -> EmbeddingProfile:
        """The profile of ``model`` (default: the configured one).

        A key with a tag matches that model only; a bare key matches the whole family, so
        ``nomic-embed-text:latest`` and ``qwen3-embedding:8b`` resolve. Unknown models get no
        prefixes and no floor.
        """
        name = model or self.model
        for key, profile in self.profiles.items():
            if ":" in key and same_model(key, name):
                return profile
        family = model_family(name)
        for key, profile in self.profiles.items():
            if ":" not in key and key.strip().lower() == family:
                return profile
        return EmbeddingProfile()


class ChunkingSettings(_Section):
    max_chunk_chars: int = Field(default=4500, gt=0)  # ~1500 tokens of code, under num_ctx
    target_chunk_chars: int = Field(default=1800, gt=0)  # small neighbours merge up to this
    min_chunk_chars: int = Field(default=400, ge=0)
    line_overlap: int = Field(default=6, ge=0)  # overlap when an oversized unit is split by lines
    max_chunks_per_file: int = Field(default=300, gt=0)
    max_chunks_per_doc: int = Field(default=1500, gt=0)  # PDFs / Office documents (books)
    max_data_file_kb: int = Field(default=512, gt=0)  # .json/.xml/... above this are data dumps
    # Raw text kept for snippets; covers a whole chunk (max_chunk_chars) plus its header line.
    stored_text_chars: int = Field(default=5000, gt=0)
    worker_batch_files: int = Field(default=16, gt=0)


class ImageSettings(_Section):
    """Images become text (OCR, optional caption) so they share the text embedding space."""

    enable_captions: bool = False  # off by default; runs only during idle indexing
    caption_model: str = "qwen2.5vl:3b"
    min_pixels: int = Field(default=150, gt=0)  # skip icons/logos below this on both sides
    max_per_doc: int = Field(default=50, gt=0)  # pictures inside one document
    # Whole scanned pages (PDF pages without text, TIFF pages) read with OCR per document.
    max_scanned_pages: int = Field(default=500, gt=0)
    max_decode_pixels: int = Field(default=200_000_000, gt=0)  # decompression-bomb guard
    thumbnail_size: int = Field(default=480, gt=0)
    ocr_max_dimension: int = Field(default=4000, gt=0)


class DocTypeRule(_Section):
    """Regex evidence for one document type (all case-insensitive)."""

    filename: tuple[str, ...] = ()  # matched against the file name
    headings: tuple[str, ...] = ()  # matched against whole lines (section headings)
    keywords: tuple[str, ...] = ()  # matched anywhere in the text
    path: tuple[str, ...] = ()  # matched against the full path with forward slashes


def _default_doctype_rules() -> dict[str, DocTypeRule]:
    return {
        "resume": DocTypeRule(
            filename=(r"resume", r"(?<![a-z])cv(?![a-z])", r"curriculum"),
            headings=(r"(work )?experience", r"education", r"skills", r"projects", r"summary"),
            keywords=(r"references available", r"professional experience"),
        ),
        "cover_letter": DocTypeRule(
            filename=(r"cover[ _-]?letter",),
            headings=(),
            keywords=(
                r"dear (hiring|sir|madam|mr|ms)",
                r"sincerely",
                r"i am writing to (apply|express)",
            ),
        ),
        "jd": DocTypeRule(
            filename=(r"(?<![a-z])jd(?![a-z])", r"job[ _-]?(description|posting)"),
            headings=(
                r"responsibilities",
                r"requirements",
                r"qualifications",
                r"about the (role|job)",
                r"what you('| wi)ll do",
                r"nice to have",
                r"benefits",
            ),
            keywords=(
                r"we are (hiring|looking for)",
                r"years of experience",
                r"apply now",
                r"equal opportunity",
            ),
        ),
        "invoice": DocTypeRule(
            filename=(r"invoice", r"receipt"),
            headings=(r"bill to", r"amount due", r"subtotal"),
            keywords=(r"invoice (no|number|#)", r"amount due", r"\btotal\b", r"due date"),
        ),
        "paper": DocTypeRule(
            headings=(r"abstract", r"introduction", r"references", r"related work", r"conclusion"),
            keywords=(r"\bdoi\b", r"arxiv", r"et al\."),
        ),
        "plan": DocTypeRule(
            path=(r"/plans/", r"/\.claude/", r"plan\.md$"),
            filename=(r"plan",),
            headings=(r"context", r"verification", r"steps", r"build order", r"plan"),
        ),
        "notes": DocTypeRule(
            path=(r"/memory/", r"/notes?/"),
            filename=(r"notes?", r"todo", r"journal"),
        ),
    }  # fmt: skip


class DocTypeSettings(_Section):
    """Document classification and version grouping (see ``localdoc_finder.core.doctypes``)."""

    rules: dict[str, DocTypeRule] = Field(default_factory=_default_doctype_rules)
    threshold: float = Field(default=0.4, ge=0, le=1)  # below this a document is "other"
    prototype_weight: float = Field(default=0.4, ge=0, le=1)
    version_similarity: float = Field(default=0.9, gt=0, le=1)
    versioned_types: frozenset[str] = frozenset(
        {"resume", "cover_letter", "jd", "invoice", "paper"}
    )
    full_text_max_chars: int = Field(default=20_000, gt=0)  # larger documents keep no full text


class ModelSettings(_Section):
    """Role-based model selection (see ``localdoc_finder.core.models``)."""

    overrides: dict[str, str] = Field(default_factory=dict)  # role -> model name
    refresh_seconds: int = Field(default=3600, gt=0)  # re-discover installed models this often
    # Whether the embedder stays loaded beside a local chat model (``core.models.residency``):
    # "auto" keeps both when they fit, else swaps; "embed_on_cpu" leaves the GPU to chat.
    placement: Literal["auto", "keep_both", "embed_on_cpu", "swap"] = "auto"
    swap_notice: bool = True  # say once per run when the two models must swap


class FeatureSettings(_Section):
    """The optional features. Search is always on; these need a chat model, so they start off."""

    chat: bool = False  # answers from your files with citations, and chat about pinned files


class ChatSettings(_Section):
    """Chat / Compare / ``ldf ask``. The chat model is loaded on demand and unloaded afterwards."""

    num_ctx: int = Field(default=8192, gt=0)  # what fits next to the embedder-free VRAM budget
    keep_alive: str = "10m"  # how long the model stays loaded between follow-up questions
    idle_unload_seconds: int = Field(default=600, gt=0)
    temperature: float = Field(default=0.2, ge=0, le=2)
    context_token_budget: int = Field(default=5000, gt=0)  # retrieved or pinned text per prompt
    history_token_budget: int = Field(default=1500, gt=0)
    retrieve_chunks: int = Field(default=20, gt=0)
    # Packing limits, off by default: the eval showed no setting that beat sending everything.
    source_min_relative_score: float = Field(default=0.0, ge=0, le=1)  # of the best hit's score
    max_sources: int = Field(default=50, gt=0)  # numbered sources per prompt
    code_routing: bool = True  # code-heavy context goes to the ``code_chat`` role


class PrivacySettings(_Section):
    """What may leave the machine. Local models are never filtered; cloud requests always are."""

    # Never sent to a cloud model: matched against the lowercase full path with "/" separators.
    never_send_globs: tuple[str, ...] = (
        "**/.claude/projects/*/memory/**",
        "**/.claude/memory/**",
    )
    never_send_doc_types: frozenset[str] = frozenset()
    redact_personal: bool = False  # name, email, phone, address, profile URLs -> placeholders
    known_names: tuple[str, ...] = ()  # extra names to redact when redact_personal is on
    mask_ids_locally: bool = False  # also mask IDs for local models (off: nothing leaves)


class CloudProviderSettings(_Section):
    """One OpenAI-compatible endpoint: OpenAI, OpenRouter, LM Studio, vLLM, Groq, ..."""

    base_url: str
    label: str = ""
    models: dict[str, str] = Field(default_factory=dict)  # role -> model id
    # USD per million tokens (input, output) for models whose catalog gives no pricing.
    pricing: dict[str, tuple[float, float]] = Field(default_factory=dict)
    preset: str = "custom"  # a key of ``PRESETS``: model filtering, JSON mode, extra headers
    favorites: list[str] = Field(default_factory=list)  # model ids starred in the pickers

    @field_validator("preset")
    @classmethod
    def _known_preset(cls, value: str) -> str:
        if value not in PRESETS:
            raise ValueError(f"unknown preset {value!r}; choose from {', '.join(sorted(PRESETS))}")
        return value


# Roles that reason over documents to answer the user; they prefer an active cloud provider.
CLOUD_FIRST_ROLES = frozenset({ROLE_CHAT, ROLE_CODE_CHAT})


class CloudSettings(_Section):
    """Cloud routing. Empty by default: nothing is sent anywhere until a provider is added."""

    providers: dict[str, CloudProviderSettings] = Field(default_factory=dict)
    active: str | None = None  # key of the provider used for cloud calls
    routing: dict[str, Literal["local", "cloud", "auto"]] = Field(default_factory=dict)
    monthly_budget_usd: float | None = Field(default=None, gt=0)
    max_output_tokens: int = Field(default=2048, gt=0)  # cap on every cloud reply: it is billed
    # A routed cloud call that fails is answered by the local model instead (never for an explicit
    # "Answer better": the user asked for the cloud and sees the error).
    fallback_to_local: bool = True

    def policy(self, role: str) -> str:
        """The user's choice for ``role``. Unset, the roles that reason over documents (chat,
        code chat) use the cloud once a provider is active, because cloud models
        answer better and faster; with no provider, and for every other role, it is ``local``."""
        chosen = self.routing.get(role)
        if chosen is not None:
            return chosen
        return "cloud" if self.active and role in CLOUD_FIRST_ROLES else "local"

    def chose(self, role: str) -> bool:
        """Whether the user picked a policy for ``role`` (rather than the default)."""
        return role in self.routing


class SearchSettings(_Section):
    """Ranking: a chunk scores ``vector_weight`` x its similarity above the model's floor (scaled
    to 0..1) plus ``keyword_weight`` x its BM25 score relative to the query's best."""

    candidates: int = Field(default=60, gt=0)
    results: int = Field(default=25, gt=0)
    vector_weight: float = Field(default=0.7, ge=0)
    keyword_weight: float = Field(default=0.3, ge=0)
    multi_hit_bonus: float = Field(default=0.15, ge=0)  # x the file's second-best chunk
    filename_weight: float = Field(default=0.5, ge=0)  # x the share of query words in the name
    filename_exact_bonus: float = Field(default=1.0, ge=0)  # the query is the file name
    current_project_boost: float = Field(default=1.15, ge=1)
    # A result scoring below (1 - relative_gap) x the best one is marked weak (shown, ranked last).
    relative_gap: float = Field(default=0.5, ge=0, le=1)
    # A keyword or file-name match vouches for a result only when it covers this share of the
    # query's words; similarity above the embedder's floor vouches on its own.
    min_term_coverage: float = Field(default=0.5, ge=0, le=1)
    hotkey: str = "ctrl+alt+space"  # Alt+Space belongs to Windows and PowerToys Run
    vector_index_min_rows: int = Field(default=100_000, gt=0)  # flat search below, IVF_PQ above
    # Chunks with fewer letters and digits than this (a blank scan, a photo with no text) are
    # left out of the vector leg: their embedding is near the average and matched everything.
    # They are still found by keyword and by file name.
    min_content_chars: int = Field(default=20, ge=0)
    # A model re-reads the top candidates against the query (needs a model for the reranker
    # role). Off until `ldf eval` shows it helps on your files.
    rerank: bool = False
    # Search is type-as-you-go: reranking it costs one small-LLM call per candidate and loads
    # that LLM beside the embedder. Only used when `rerank` is on too.
    rerank_search: bool = False
    rerank_top_n: int = Field(default=20, gt=0)
    rerank_blend: float = Field(
        default=0.6, ge=0, le=1
    )  # share of the model's verdict in the score
    rerank_timeout_seconds: float = Field(default=20.0, gt=0)  # past this the retrieval order stays
    # When Ask or Chat will answer with the cloud model, that model first re-reads the retrieved
    # passages (one extra request) so files that only mention the words drop below the ones that
    # answer. Independent of `rerank`, which controls the local reranker; never used by Search.
    # Skipped without a prompt while cloud consent has not been given.
    cloud_rerank: bool = True


class AppSettings(_Section):
    start_with_windows: bool = True  # register the watcher and tray app with Task Scheduler
    theme: Literal["system", "light", "dark"] = "light"  # "system" follows the Windows setting


class UpdateSettings(_Section):
    auto_check: bool = True  # look for a new release in the background (at start, then daily)
    repo_url: str = ""  # GitHub repository to update from; empty uses the one built in


class StorageSettings(_Section):
    data_dir: Path = Field(default_factory=default_data_dir)


# --------------------------------------------------------------------------- root
class Settings(BaseSettings):
    """Application settings; see the module docstring for precedence."""

    model_config = SettingsConfigDict(
        env_prefix="LDF_",
        env_nested_delimiter="__",
        env_file=None,  # chosen per load: only the settings folder's .env, never the cwd's
        env_file_encoding="utf-8",
        extra="ignore",  # a shared .env may hold unrelated keys; TOML keys are checked in load
        frozen=True,
    )

    schema_version: int = SCHEMA_VERSION
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    ollama_host: str = "http://127.0.0.1:11434"
    scope: ScopeSettings = Field(default_factory=ScopeSettings)
    power: PowerSettings = Field(default_factory=PowerSettings)
    idle: IdleSettings = Field(default_factory=IdleSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    images: ImageSettings = Field(default_factory=ImageSettings)
    doctypes: DocTypeSettings = Field(default_factory=DocTypeSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    features: FeatureSettings = Field(default_factory=FeatureSettings)
    chat: ChatSettings = Field(default_factory=ChatSettings)
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    cloud: CloudSettings = Field(default_factory=CloudSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    app: AppSettings = Field(default_factory=AppSettings)
    updates: UpdateSettings = Field(default_factory=UpdateSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    # Where these settings were read from; not a user setting (``load_settings`` fills it in).
    settings_file: Path | None = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="after")
    def _embedding_provider_is_configured(self) -> "Settings":
        provider = self.embedding.provider
        if provider is not None and provider not in self.cloud.providers:
            known = ", ".join(sorted(self.cloud.providers)) or "none"
            raise ValueError(
                f"embedding.provider is {provider!r} but cloud.providers has no such entry "
                f"(configured: {known}); add it with `ldf cloud add` or clear embedding.provider"
            )
        return self

    def settings_path(self) -> Path:
        """The file settings are saved to: the one they were loaded from.

        Never ``storage.data_dir / settings.toml`` for a loaded configuration: a ``[storage]
        data_dir`` entry moves the index, but ``settings.toml`` itself stays where it is read.
        """
        return self.settings_file or self.storage.data_dir / SETTINGS_FILENAME

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Environment beats ``.env`` beats the TOML file (passed as init kwargs)."""
        assert isinstance(env_settings, EnvSettingsSource)
        assert isinstance(dotenv_settings, DotEnvSettingsSource)
        return (env_settings, dotenv_settings, init_settings)


def migrate(
    raw: Mapping[str, Any], migrations: Mapping[int, Migration] | None = None
) -> RawSettings:
    """Upgrade a raw settings mapping to ``SCHEMA_VERSION``; a missing version means current."""
    steps = MIGRATIONS if migrations is None else migrations
    data: RawSettings = dict(raw)
    version = data.get("schema_version", SCHEMA_VERSION)
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise SettingsError(f"invalid schema_version: {version!r}")
    if version > SCHEMA_VERSION:
        raise SettingsError(
            f"settings schema_version {version} is newer than this app supports ({SCHEMA_VERSION})"
        )
    while version < SCHEMA_VERSION:
        step = steps.get(version)
        if step is None:
            raise SettingsError(f"no migration from settings schema_version {version}")
        data = step(data)
        version += 1
        data["schema_version"] = version
    return data


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from ``path`` (default ``<data dir>/settings.toml``); missing is fine."""
    toml_path = path if path is not None else _default_settings_path()
    raw: RawSettings = {}
    if toml_path.is_file():
        try:
            with toml_path.open("rb") as handle:
                raw = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise SettingsError(f"cannot read {toml_path}: {exc}") from exc
    try:
        data = migrate(raw)
        unknown = sorted(set(data) - set(Settings.model_fields))
        if unknown:
            raise SettingsError(f"unknown settings keys in {toml_path}: {', '.join(unknown)}")
        # A repo's own .env must not steer the app (an Ollama host or cloud URL, for instance),
        # so only the .env beside settings.toml counts.
        # ``_env_file`` is a runtime option of pydantic-settings that its stubs do not declare.
        data.pop("settings_file", None)  # the file cannot name itself; it is recorded below
        return Settings(
            **{**data, "_env_file": toml_path.parent / ".env", "settings_file": toml_path}
        )
    except ValueError as exc:  # pydantic.ValidationError subclasses ValueError
        if isinstance(exc, SettingsError):
            raise
        raise SettingsError(f"invalid settings in {toml_path}: {exc}") from exc


def _default_settings_path() -> Path:
    override = os.environ.get("LDF_STORAGE__DATA_DIR")
    if override:
        return Path(override) / SETTINGS_FILENAME
    rename_data_dir(old_name_data_dir(), _local_base() / DATA_DIR_NAME)
    migrate_legacy_data(legacy_data_dir(), default_data_dir())
    return default_data_dir() / SETTINGS_FILENAME
