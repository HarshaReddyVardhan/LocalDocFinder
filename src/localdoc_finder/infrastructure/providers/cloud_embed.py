"""Cloud search embedder: an OpenAI-compatible ``/embeddings`` endpoint behind the same contract
as the local Ollama embedder.

Choosing a cloud embedder in Settings is the user's consent, so there is no per-request prompt.
The guarantees that remain are the ones cloud chat has:

* every text is masked first (government/financial IDs always, personal details when that option
  is on) with the filter chat uses, deterministically, so one text always gives one vector;
* every request is priced and recorded in the monthly usage ledger cloud chat writes to, and is
  refused with ``ProviderError`` once the monthly budget is spent (retrieval then falls back to
  keyword search, and the indexer stops softly and resumes later);
* files under the never-send rules are not embedded at all (see ``Indexer``).
"""

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Protocol

import numpy as np

from localdoc_finder.application.health import month_start
from localdoc_finder.application.ports.providers import (
    EmbeddingBatch,
    EmbedKind,
    Interrupted,
    ProviderError,
    ProviderUnavailableError,
    ProviderUnreachableError,
    Usage,
    normalise_vectors,
)
from localdoc_finder.application.ports.store import StateStore
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.settings import EmbeddingSettings
from localdoc_finder.domain.prompts.tokens import estimate_tokens

logger = logging.getLogger(__name__)

# One request's size. Services cap the inputs and total tokens per request (Mistral the tightest,
# about 16k tokens); a chunk is at most ~4500 characters, so this keeps a batch comfortably under.
_MAX_BATCH_TEXTS = 64
_MAX_BATCH_CHARS = 40_000
_QUERY_CACHE_SIZE = 256  # query vectors kept, so a repeated or re-typed query skips the network
_RETRY_BACKOFF_SECONDS = 0.5  # one short wait, then one more try, for a transient blip
_BLANK_TEXT = " "  # services reject an empty input; a text that masks to nothing sends this


class EmbeddingBudgetError(ProviderError):
    """The monthly cloud budget would be exceeded, or cannot be enforced (unknown price)."""


class EmbeddingBackend(Protocol):
    """The cloud service as the embedder uses it (``OpenAICompatibleProvider``)."""

    name: str
    label: str

    def embed(self, model: str, texts: list[str]) -> EmbeddingBatch: ...

    def estimate_cost(self, model: str, usage: Usage) -> float: ...

    def has_price(self, model: str) -> bool: ...


class UnavailableBackend:
    """Stands in when the provider cannot be used (no API key): every call says why.

    Search then falls back to keywords and indexing waits, instead of the app failing to start.
    """

    def __init__(self, name: str, label: str, reason: str) -> None:
        self.name = name
        self.label = label
        self._reason = reason

    def embed(self, model: str, texts: list[str]) -> EmbeddingBatch:
        raise ProviderUnavailableError(self._reason)

    def estimate_cost(self, model: str, usage: Usage) -> float:
        return 0.0

    def has_price(self, model: str) -> bool:
        return True


class CloudEmbedder:
    """Embeds text through a cloud provider; interchangeable with ``OllamaProvider`` for search."""

    def __init__(
        self,
        backend: EmbeddingBackend,
        embedding: EmbeddingSettings,
        privacy: PrivacyFilter,
        state: StateStore,
        monthly_budget_usd: float | None = None,
        *,
        dim: int | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._backend = backend
        self._embedding = embedding
        self._privacy = privacy
        self._state = state
        self._budget = monthly_budget_usd
        self._clock = clock
        self._sleep = sleep
        self._dim = dim  # known from the index's recorded dimension, else probed on first use
        self._cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------------ identity
    @property
    def provider_name(self) -> str:
        return self._backend.name

    @property
    def label(self) -> str:
        return self._backend.label

    @property
    def embed_model(self) -> str:
        return self._embedding.model

    @property
    def identity(self) -> str:
        return self._embedding.identity

    @property
    def dim(self) -> int:
        """Output dimension: the recorded one, else probed with one tiny request."""
        if self._dim is None:
            self._dim = int(self._request(["dimension probe"]).shape[1])
        return self._dim

    # ------------------------------------------------------------------ embedding
    def embed(
        self,
        texts: list[str],
        kind: EmbedKind = "doc",
        cpu: bool = False,  # a local-only placement hint
        stop_check: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Masked, prefixed and batched; one L2-normalised row per text."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if kind == "query":
            return self._embed_queries(texts, stop_check)
        return self._embed_batches(texts, kind, stop_check)

    def embed_query(self, query: str, cpu: bool = False) -> np.ndarray:
        vector: np.ndarray = self.embed([query], kind="query", cpu=cpu)[0]
        return vector

    def _embed_queries(self, texts: list[str], stop_check: Callable[[], bool] | None) -> np.ndarray:
        """Queries through the small LRU cache: only the ones not seen lately are sent."""
        with self._cache_lock:
            known = {
                t: self._cache[("query", t)] for t in set(texts) if ("query", t) in self._cache
            }
            for text in known:
                self._cache.move_to_end(("query", text))
        missing = [t for t in dict.fromkeys(texts) if t not in known]
        if missing:
            fresh = self._embed_batches(missing, "query", stop_check)
            with self._cache_lock:
                for text, vector in zip(missing, fresh, strict=True):
                    known[text] = vector
                    self._cache[("query", text)] = vector
                while len(self._cache) > _QUERY_CACHE_SIZE:
                    self._cache.popitem(last=False)
        stacked: np.ndarray = np.vstack([known[t] for t in texts])
        return stacked

    def _embed_batches(
        self, texts: list[str], kind: EmbedKind, stop_check: Callable[[], bool] | None
    ) -> np.ndarray:
        profile = self._embedding.profile_for()
        prefix = profile.query if kind == "query" else profile.document
        # Masking comes first and is never skipped: nothing below sees the original text.
        prepared = [(prefix + self._privacy.mask_for_embedding(t)) or _BLANK_TEXT for t in texts]
        out: list[np.ndarray] = []
        for batch in _batches(prepared):
            if stop_check is not None and stop_check():
                raise Interrupted
            out.append(self._request(batch))
        stacked: np.ndarray = np.vstack(out)
        return stacked

    def _request(self, batch: list[str]) -> np.ndarray:
        """One priced, recorded request; ``batch`` is already masked."""
        model = self._embedding.model
        estimated = sum(estimate_tokens(t) for t in batch)
        self._check_budget(model, estimated)
        response = self._embed_with_retry(model, batch)
        if len(response.vectors) != len(batch):
            raise ProviderError(
                f"{self.label}: expected {len(batch)} vectors, got {len(response.vectors)}"
            )
        tokens = response.prompt_tokens or estimated
        self._state.record_usage(
            self._backend.name, model, tokens, 0, self._backend.estimate_cost(model, Usage(tokens))
        )
        vectors = np.asarray(response.vectors, dtype=np.float32)
        return normalise_vectors(vectors, self._embedding.dim)

    def _embed_with_retry(self, model: str, batch: list[str]) -> EmbeddingBatch:
        """One retry after a short backoff when the service is briefly unavailable (rate limit
        or blip). Not for a key or request error, nor when it was just found unreachable."""
        try:
            return self._backend.embed(model, batch)
        except ProviderUnreachableError:
            raise
        except ProviderUnavailableError as exc:
            logger.info("cloud embed: transient failure, retrying once: %s", exc)
        self._sleep(_RETRY_BACKOFF_SECONDS)
        return self._backend.embed(model, batch)

    def _check_budget(self, model: str, tokens: int) -> None:
        """Refuse a request the monthly budget cannot cover; same rule as cloud chat."""
        if self._budget is None:
            return
        if not self._backend.has_price(model):
            raise EmbeddingBudgetError(
                f"the price of {model} is unknown, so the monthly budget cannot be enforced; set "
                f"it under cloud.providers.{self._backend.name}.pricing or turn the budget off"
            )
        worst = self._backend.estimate_cost(model, Usage(tokens))
        spent = self._state.spend_since(month_start(self._clock()))
        if spent + worst > self._budget:
            raise EmbeddingBudgetError(
                f"the monthly cloud budget (${self._budget:.2f}) would be exceeded "
                f"(${spent:.2f} spent, this request could cost ${worst:.4f})"
            )

    # ------------------------------------------------------------------ local-embedder hooks
    def warm_embedder(self, cpu: bool = False) -> None:
        """Nothing to load: a warm-up request would only cost money."""

    def unload_embedder(self) -> None:
        """Nothing is resident: the model runs in the cloud."""

    def resident_vram_mb(self) -> int:
        return 0


def _batches(texts: list[str]) -> list[list[str]]:
    """``texts`` split into requests of at most ``_MAX_BATCH_TEXTS`` and ``_MAX_BATCH_CHARS``."""
    out: list[list[str]] = []
    batch: list[str] = []
    size = 0
    for text in texts:
        if batch and (len(batch) >= _MAX_BATCH_TEXTS or size + len(text) > _MAX_BATCH_CHARS):
            out.append(batch)
            batch, size = [], 0
        batch.append(text)
        size += len(text)
    if batch:
        out.append(batch)
    return out
