"""Provider contracts. Skills depend on these protocols, never on ollama or openai directly."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from localdoc_finder.domain.errors import LdfError

EmbedKind = Literal["query", "doc"]

CAP_EMBEDDING = "embedding"
CAP_COMPLETION = "completion"
CAP_VISION = "vision"
CAP_TOOLS = "tools"
CAP_THINKING = "thinking"


class ProviderError(LdfError, RuntimeError):
    """A provider call failed."""


class ProviderUnavailableError(ProviderError):
    """The provider cannot be reached (server down, no key, offline)."""


class ProviderUnreachableError(ProviderUnavailableError):
    """The provider was found unreachable moments ago; the call was not even tried."""


class ModelNotFoundError(ProviderError):
    """The requested model is not installed or not offered by the provider."""


class InvalidJsonError(ProviderError):
    """The model answered, but not with parseable JSON (worth one more try)."""


class Interrupted(Exception):  # noqa: N818  # control-flow signal, not an error
    """Raised between embedding batches when the caller's ``stop_check`` says to stop."""


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class EmbeddingBatch:
    """One embeddings request's answer: a vector per input text, in input order."""

    vectors: list[list[float]]
    prompt_tokens: int = 0  # 0 when the service did not report usage


@dataclass(frozen=True)
class ChatOptions:
    num_ctx: int = 8192
    temperature: float = 0.2
    keep_alive: str | int = "10m"
    cpu: bool = False  # run on CPU (num_gpu=0) so the GPU stays free
    max_tokens: int | None = None  # cap on the reply length (a cloud reply is billed per token)
    # "low" asks a reasoning model to think less before answering; providers that do not support
    # it ignore this (cloud only).
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class ChatChunk:
    """One streamed piece. ``usage`` is set on the final chunk only."""

    text: str = ""
    usage: Usage | None = None
    # Set on the first chunk when the answer did not come from the route that was asked for
    # (a cloud failure answered by the local model).
    notice: str | None = None


@dataclass(frozen=True)
class JsonResult:
    data: Any
    usage: Usage = field(default_factory=Usage)
    notice: str | None = None  # as ``ChatChunk.notice``


@dataclass(frozen=True)
class ModelInfo:
    name: str
    provider: str
    size_bytes: int | None = None
    parameter_size: str | None = None
    quantization: str | None = None
    context_length: int | None = None
    capabilities: frozenset[str] = frozenset()

    @property
    def is_embedding(self) -> bool:
        return CAP_EMBEDDING in self.capabilities


@dataclass(frozen=True)
class PullProgress:
    status: str
    completed: int = 0
    total: int = 0

    @property
    def fraction(self) -> float:
        return self.completed / self.total if self.total else 0.0


def normalise_vectors(vectors: np.ndarray, max_dim: int) -> np.ndarray:
    """Matryoshka-truncate to ``max_dim`` columns, then L2-normalise each row."""
    if vectors.shape[1] > max_dim:
        vectors = vectors[:, :max_dim]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalised: np.ndarray = (vectors / norms).astype(np.float32)
    return normalised


@runtime_checkable
class ChatProvider(Protocol):
    name: str

    def stream_chat(
        self, messages: list[Message], model: str, options: ChatOptions | None = None
    ) -> Iterator[ChatChunk]: ...

    def chat_json(
        self,
        messages: list[Message],
        model: str,
        schema: dict[str, Any],
        options: ChatOptions | None = None,
    ) -> JsonResult: ...

    def list_models(self) -> list[ModelInfo]: ...

    def capabilities(self, model: str) -> frozenset[str]: ...

    def estimate_cost(self, model: str, usage: Usage) -> float:
        """Estimated USD cost; local providers return 0."""
        ...


class LocalModelServer(ChatProvider, Protocol):
    """A chat provider that also manages model residency and downloads (Ollama).

    ``LlmGateway`` and ``ModelManager`` use exactly these members beyond ``ChatProvider``.
    """

    def prewarm(self, model: str, options: ChatOptions | None = None) -> None:
        """Start loading ``model`` (empty request) so the first answer has no load delay."""
        ...

    def unload(self, model: str) -> None:
        """Release ``model``'s memory immediately."""
        ...

    def unload_embedder(self) -> None:
        """Release the embedder's VRAM now."""
        ...

    def pull(self, model: str) -> Iterator[PullProgress]:
        """Download ``model``, yielding progress for a progress bar."""
        ...


@runtime_checkable
class EmbedProvider(Protocol):
    name: str

    def embed(self, texts: list[str], kind: EmbedKind = "doc", cpu: bool = False) -> np.ndarray:
        """L2-normalised vectors, one row per text."""
        ...


class Embedder(Protocol):
    """What the search index needs from an embedding backend, local (Ollama) or cloud.

    ``cpu`` is a local-only hint a cloud embedder ignores; ``warm_embedder`` and
    ``unload_embedder`` manage local VRAM and are no-ops for a cloud embedder, so callers never
    need to know which kind they hold.
    """

    @property
    def embed_model(self) -> str: ...

    @property
    def identity(self) -> str:
        """What the index records as its model (``embedding_identity``)."""
        ...

    @property
    def dim(self) -> int: ...

    def embed(
        self,
        texts: list[str],
        kind: EmbedKind = "doc",
        cpu: bool = False,
        stop_check: Callable[[], bool] | None = None,
    ) -> np.ndarray: ...

    def embed_query(self, query: str, cpu: bool = False) -> np.ndarray: ...

    def warm_embedder(self, cpu: bool = False) -> None: ...

    def unload_embedder(self) -> None: ...
