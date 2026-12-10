"""Storage port: the state database and vector index contracts, plus their shared data types.

Adapters live in ``infrastructure.store``. Callers outside that package depend on the protocols
here, so a test (or another backend) can stand in for SQLite and LanceDB.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeAlias

if TYPE_CHECKING:  # numpy is heavy; the always-on watcher imports this module for constants
    import numpy as np

from localdoc_finder.domain.errors import LdfError

MAX_STORED_MESSAGES = 400  # per chat session
MAX_SEARCH_HISTORY = 50  # remembered queries
EMBEDDER_APPROVED_KEY = "embedder_change_approved"  # the model whose index rebuild the user OK'd
INDEXING_PAUSED_KEY = "indexing_paused"  # "1" while the user has paused indexing
PROGRESS_KEY = "last_queue_progress"  # meta key stamped whenever queue items are finished
FAILED_HASH = "failed"  # manifest hash of a file given up on (never equals a real digest)
STATE_FILENAME = "state.sqlite"
CHAT_LOCK = "chat"  # held while a chat session is active; the indexing worker never runs then
STALE_PATHS_KEY = "stale_paths"  # case-variant duplicates whose search rows must be removed

CHUNKS = "chunks"
DOCUMENTS = "documents"
CHUNK_VECTOR = "vector"
DOC_VECTOR = "doc_vector"
LANCE_DIRNAME = "lance"
SCHEMA_VERSION_KEY = "lance_schema_version"  # state-db meta key holding the index layout version

CHUNK_COLUMNS = [
    "text",
    "path",
    "project",
    "kind",
    "source",
    "ext",
    "symbol",
    "start_line",
    "end_line",
    "page",
    "chunk_hash",
    "model_id",
    "mtime",
    "content_chars",
    "name",
    "search_text",
]
DOCUMENT_COLUMNS = [
    "path",
    "project",
    "doc_type",
    "title",
    "full_text",
    "version_group",
    "modified_at",
    "model_id",
]

# One stored row: column names vary by table and LanceDB returns plain dicts.
Row = dict[str, Any]
LanceTable: TypeAlias = Any  # lancedb ships no usable type information


def sql_quote(value: str) -> str:
    """Quote a string literal for a LanceDB SQL filter."""
    return "'" + value.replace("'", "''") + "'"


class QueueItem(NamedTuple):
    path: str
    op: str
    seq: int


class ManifestEntry(NamedTuple):
    mtime_ns: int
    size: int
    content_hash: str


@dataclass(frozen=True)
class IndexedFile:
    """One manifest row for display: a file the index knows, or gave up on (``failed``)."""

    path: str
    size: int
    indexed_at: float
    failed: bool


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    created_at: float


@dataclass(frozen=True)
class ChatSession:
    id: int
    title: str
    updated_at: float


@dataclass(frozen=True)
class UsageTotal:
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


class StateError(LdfError, RuntimeError):
    """The state database is unusable (for example, written by a newer version)."""


class ModelMismatchError(LdfError, RuntimeError):
    """The index was built with another embedding model or dimension than the one configured."""


class IndexRebuildingError(LdfError, RuntimeError):
    """The configured embedder differs from the one that built the index; until the rebuild
    replaces the old vectors, a query vector cannot be compared with them."""


class IndexSchemaError(LdfError, RuntimeError):
    """The index was written by a newer version of the app than this one."""


class StateStore(Protocol):
    """Manifest, work queue, meta values, chat sessions, locks, model catalog and usage."""

    @property
    def data_dir(self) -> Path: ...

    def close(self) -> None: ...

    # meta
    def get_meta(self, key: str, default: str | None = None) -> str | None: ...

    def set_meta(self, key: str, value: str) -> None: ...

    def delete_meta(self, key: str) -> None: ...

    # manifest
    def manifest_get(self, path: str) -> ManifestEntry | None: ...

    def manifest_all(self) -> dict[str, tuple[int, int]]: ...

    def canonical_path(self, path: str) -> str: ...

    def take_stale_paths(self) -> list[str]: ...

    def manifest_set(self, path: str, mtime_ns: int, size: int, content_hash: str) -> None: ...

    def manifest_delete(self, path: str) -> None: ...

    def manifest_clear(self) -> None: ...

    def manifest_under(self, prefix: str) -> list[str]: ...

    def manifest_list(
        self, contains: str = "", *, failed_only: bool = False, limit: int = 50
    ) -> list[IndexedFile]: ...

    def manifest_indexed_at(self, paths: Iterable[str]) -> dict[str, float]: ...

    def manifest_count(self) -> int: ...

    # queue
    def enqueue(
        self, path: str, op: str = "upsert", priority: float = 0.0, delay: float = 0.0
    ) -> None: ...

    def enqueue_many(self, items: Iterable[tuple[str, str, float]]) -> int: ...

    def queue_size(self, due_only: bool = False) -> int: ...

    def clear_queue(self) -> None: ...

    def claim(self, limit: int, ignore_debounce: bool = False) -> list[QueueItem]: ...

    def done(self, items: Iterable[tuple[str, int]]) -> None: ...

    def fail(self, path: str, delay: float = 300.0) -> None: ...

    def defer(self, path: str, delay: float) -> None: ...

    # locks
    def acquire_lock(self, name: str, owner: str, ttl_seconds: float) -> bool: ...

    def release_lock(self, name: str, owner: str) -> None: ...

    def lock_held(self, name: str) -> bool: ...

    # chat sessions
    def create_session(self, title: str, context: dict[str, Any] | None = None) -> int: ...

    def add_message(self, session_id: int, role: str, content: str) -> None: ...

    def messages(self, session_id: int) -> list[ChatMessage]: ...

    def session_context(self, session_id: int) -> dict[str, Any]: ...

    def set_session_context(self, session_id: int, context: dict[str, Any]) -> None: ...

    def sessions(self, limit: int = 50) -> list[ChatSession]: ...

    # search history
    def record_search(self, query: str) -> None: ...

    def recent_searches(self, limit: int = MAX_SEARCH_HISTORY) -> list[str]: ...

    def clear_search_history(self) -> None: ...

    # model catalog and usage
    def replace_models(self, provider: str, models: Iterable[dict[str, Any]]) -> None: ...

    def list_models(self, provider: str | None = None) -> list[dict[str, Any]]: ...

    def record_usage(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float = 0.0,
    ) -> None: ...

    def usage_totals(self, since: float = 0.0) -> list[UsageTotal]: ...

    def spend_since(self, since: float, provider: str | None = None) -> float: ...


class VectorStore(Protocol):
    """Chunk and document tables bound to one embedding model."""

    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int | None:
        """The vector size of a writable store; ``None`` for a read-only one."""
        ...

    @property
    def chunks(self) -> LanceTable | None: ...

    @property
    def documents(self) -> LanceTable | None: ...

    def require_current_vectors(self) -> None: ...

    def count(self, name: str = CHUNKS) -> int: ...

    def vectors_for_hashes(self, hashes: Iterable[str]) -> dict[str, "np.ndarray"]: ...

    def delete_paths(self, paths: Iterable[str]) -> None: ...

    def doc_types_for(self, paths: Sequence[str]) -> dict[str, str]: ...

    def replace_rows(self, paths: Iterable[str], rows: list[Row]) -> None: ...

    def replace_documents(self, paths: Iterable[str], rows: list[Row]) -> None: ...

    def set_version_groups(self, groups: dict[str, str], candidates: Iterable[str]) -> None: ...

    def scan(
        self, name: str, columns: list[str], where: str = "", limit: int = 1000
    ) -> list[Row]: ...

    def has_column(self, name: str, column: str) -> bool: ...

    def vector_search(
        self,
        name: str,
        vector: "np.ndarray",
        columns: list[str],
        where: str = "",
        limit: int = 50,
        *,
        min_content_chars: int = 0,
    ) -> list[Row]: ...

    def fts_search(
        self, name: str, text: str, columns: list[str], where: str = "", limit: int = 50
    ) -> list[Row]: ...

    def maintain(self) -> None: ...
