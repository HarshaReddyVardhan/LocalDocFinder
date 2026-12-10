"""The cloud embedder: privacy first, then batching, vectors, cache and the monthly budget."""

import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import numpy as np
import openai
import pytest
from tests.core.providers.cloud_fakes import NATIVE_DIM, FakeCloudClient, make_backend

from localdoc_finder.application.ports.providers import (
    Interrupted,
    ProviderError,
    ProviderUnavailableError,
    ProviderUnreachableError,
    Usage,
)
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.scope import ScopePolicy
from localdoc_finder.application.settings import (
    EmbeddingProfile,
    EmbeddingSettings,
    PrivacySettings,
    ScopeSettings,
)
from localdoc_finder.infrastructure.providers import cloud_embed
from localdoc_finder.infrastructure.providers.cloud_embed import (
    CloudEmbedder,
    EmbeddingBudgetError,
    UnavailableBackend,
)
from localdoc_finder.infrastructure.store.sqlite import StateDb

MODEL = "text-embedding-3-small"
SSN = "123-45-6789"
SECRET_TEXT = f"Jane Doe\njane.doe@example.com\nSSN: {SSN}\nBuilt payment systems in Python."


@pytest.fixture
def state(tmp_path: Path) -> Iterator[StateDb]:
    with StateDb(tmp_path / "data") as db:
        yield db


def privacy(**kw: object) -> PrivacyFilter:
    return PrivacyFilter(PrivacySettings(**kw), ScopePolicy(ScopeSettings()))  # type: ignore[arg-type]


def make(
    state: StateDb,
    client: FakeCloudClient | None = None,
    *,
    budget: float | None = None,
    dim: int = 1024,
    priv: PrivacyFilter | None = None,
    **embedding: object,
) -> tuple[CloudEmbedder, FakeCloudClient]:
    client = client or FakeCloudClient()
    settings = EmbeddingSettings(model=MODEL, provider="openai", dim=dim, **embedding)  # type: ignore[arg-type]
    embedder = CloudEmbedder(make_backend(client), settings, priv or privacy(), state, budget)
    return embedder, client


class TestPrivacy:
    def test_an_id_number_never_reaches_the_client(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder.embed([SECRET_TEXT], kind="doc")
        embedder.embed([f"find {SSN}"], kind="query")
        sent = client.embeddings.sent_texts
        assert sent and all(SSN not in text for text in sent)
        assert "[SSN REMOVED]" in sent[0] or "REMOVED]" in sent[0]

    def test_no_text_is_sent_without_passing_the_mask(self, state: StateDb) -> None:
        calls: list[str] = []

        class Spy(PrivacyFilter):
            def mask_for_embedding(self, text: str) -> str:
                calls.append(text)
                return super().mask_for_embedding(text)

        spy = Spy(PrivacySettings(), ScopePolicy(ScopeSettings()))
        embedder, client = make(state, priv=spy)
        texts = ["one", "two", SECRET_TEXT]
        embedder.embed(texts, kind="doc")
        embedder.embed(["a query"], kind="query")
        assert calls == [*texts, "a query"]
        assert len(client.embeddings.sent_texts) == 4

    def test_personal_details_are_replaced_only_when_the_option_is_on(self, state: StateDb) -> None:
        on, client_on = make(state, priv=privacy(redact_personal=True))
        on.embed([SECRET_TEXT])
        assert "jane.doe@example.com" not in client_on.embeddings.sent_texts[0]
        off, client_off = make(state, priv=privacy(redact_personal=False))
        off.embed([SECRET_TEXT])
        assert "jane.doe@example.com" in client_off.embeddings.sent_texts[0]

    def test_masking_is_deterministic_so_vectors_are_stable(self, state: StateDb) -> None:
        embedder, client = make(state, priv=privacy(redact_personal=True))
        first = embedder.embed([SECRET_TEXT, "Contact Ann Lee <ann@x.org>"])
        second = embedder.embed(["Contact Ann Lee <ann@x.org>", SECRET_TEXT])
        sent = client.embeddings.sent_texts
        assert sent[0] == sent[3] and sent[1] == sent[2]
        np.testing.assert_allclose(first[0], second[1])

    def test_a_text_that_masks_to_nothing_is_sent_as_a_blank_not_empty(
        self, state: StateDb
    ) -> None:
        embedder, client = make(state)
        embedder.embed([""])
        assert client.embeddings.sent_texts == [" "]


class TestBatching:
    def test_texts_are_split_by_count_and_keep_their_order(self, state: StateDb) -> None:
        embedder, client = make(state)
        texts = [f"text number {i}" for i in range(150)]
        vectors = embedder.embed(texts)
        sizes = [len(call["input"]) for call in client.embeddings.calls]
        assert sizes == [64, 64, 22]
        expected = np.vstack([np.asarray(client.embeddings.vector_fn(t)) for t in texts])
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(vectors, expected, atol=1e-6)

    def test_texts_are_split_by_size(self, state: StateDb) -> None:
        embedder, client = make(state)
        big = "x" * 15_000
        embedder.embed([big, big, big, big])
        assert [len(call["input"]) for call in client.embeddings.calls] == [2, 2]

    def test_a_stop_request_is_honoured_between_batches(self, state: StateDb) -> None:
        embedder, client = make(state)
        polls = {"n": 0}

        def stop() -> bool:
            polls["n"] += 1
            return polls["n"] > 1  # let the first batch go, stop before the second

        with pytest.raises(Interrupted):
            embedder.embed([f"t{i}" for i in range(100)], stop_check=stop)
        assert len(client.embeddings.calls) == 1

    def test_the_model_is_sent_with_every_request(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder.embed(["a", "b"])
        assert client.embeddings.calls[0]["model"] == MODEL

    def test_an_empty_list_costs_nothing(self, state: StateDb) -> None:
        embedder, client = make(state, dim=8)
        out = embedder.embed([])
        assert out.shape == (0, 8) or out.shape == (0, min(8, NATIVE_DIM))
        assert len(client.embeddings.calls) == 1  # only the dimension probe


class TestVectors:
    def test_vectors_are_unit_length(self, state: StateDb) -> None:
        embedder, _ = make(state)
        norms = np.linalg.norm(embedder.embed(["alpha beta", "gamma"]), axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-6)

    def test_vectors_are_truncated_to_the_configured_dim_then_normalised(
        self, state: StateDb
    ) -> None:
        client = FakeCloudClient(dim=32)
        client.embeddings.vector_fn = lambda _text: [float(i + 1) for i in range(32)]
        embedder, _ = make(state, client, dim=8)
        vectors = embedder.embed(["alpha beta gamma"])
        assert vectors.shape == (1, 8)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
        first_eight = np.arange(1, 9, dtype=np.float32)
        np.testing.assert_allclose(vectors[0], first_eight / np.linalg.norm(first_eight))
        assert embedder.dim == 8

    def test_dim_is_probed_once(self, state: StateDb) -> None:
        embedder, client = make(state)
        assert embedder.dim == NATIVE_DIM
        assert embedder.dim == NATIVE_DIM
        assert len(client.embeddings.calls) == 1

    def test_a_recorded_dim_needs_no_probe(self, state: StateDb) -> None:
        client = FakeCloudClient()
        settings = EmbeddingSettings(model=MODEL, provider="openai")
        embedder = CloudEmbedder(make_backend(client), settings, privacy(), state, dim=NATIVE_DIM)
        assert embedder.dim == NATIVE_DIM and not client.embeddings.calls

    def test_a_wrong_number_of_vectors_is_an_error(self, state: StateDb) -> None:
        embedder, client = make(state)
        original = client.embeddings.create

        def short(**kwargs: object) -> object:
            reply = original(**kwargs)
            reply.data = reply.data[:-1]
            return reply

        client.embeddings.create = short  # type: ignore[method-assign]
        with pytest.raises(ProviderError, match="expected 2 vectors"):
            embedder.embed(["a", "b"])

    def test_profile_prefixes_apply_after_masking(self, state: StateDb) -> None:
        profiles = {MODEL: EmbeddingProfile(query="Q: ", document="D: ")}
        embedder, client = make(state, profiles=profiles)
        embedder.embed(["body"], kind="doc")
        embedder.embed(["body"], kind="query")
        assert client.embeddings.sent_texts == ["D: body", "Q: body"]

    def test_unknown_models_get_no_prefix(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder.embed(["body"], kind="query")
        assert client.embeddings.sent_texts == ["body"]


class TestQueryCache:
    def test_a_repeated_query_skips_the_network(self, state: StateDb) -> None:
        embedder, client = make(state)
        first = embedder.embed_query("how do refunds work")
        again = embedder.embed_query("how do refunds work")
        assert len(client.embeddings.calls) == 1
        np.testing.assert_array_equal(first, again)

    def test_an_edited_query_is_sent(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder.embed_query("how do refunds")
        embedder.embed_query("how do refunds work")
        assert len(client.embeddings.calls) == 2

    def test_a_mixed_batch_sends_only_the_unseen_queries(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder.embed(["a b"], kind="query")
        out = embedder.embed(["a b", "c d", "a b"], kind="query")
        assert client.embeddings.sent_texts == ["a b", "c d"]
        np.testing.assert_array_equal(out[0], out[2])

    def test_documents_are_never_cached(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder.embed(["same"], kind="doc")
        embedder.embed(["same"], kind="doc")
        assert len(client.embeddings.calls) == 2

    def test_the_cache_is_bounded_and_drops_the_oldest(
        self, state: StateDb, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cloud_embed, "_QUERY_CACHE_SIZE", 2)
        embedder, client = make(state)
        for query in ("one", "two", "three"):
            embedder.embed_query(query)
        embedder.embed_query("three")  # still cached
        embedder.embed_query("one")  # evicted: sent again
        assert client.embeddings.sent_texts == ["one", "two", "three", "one"]


class TestBudgetAndUsage:
    def test_usage_is_recorded_in_the_shared_ledger_at_the_providers_price(
        self, state: StateDb
    ) -> None:
        embedder, _ = make(state)
        embedder.embed(["alpha beta gamma delta"])
        [total] = state.usage_totals()
        assert (total.provider, total.model) == ("openai", MODEL)
        assert total.prompt_tokens > 0 and total.completion_tokens == 0
        assert total.cost_usd == pytest.approx(total.prompt_tokens * 0.02 / 1_000_000)

    def test_a_service_that_reports_no_usage_is_estimated(self, state: StateDb) -> None:
        client = FakeCloudClient()
        client.embeddings.report_usage = False
        embedder, _ = make(state, client)
        embedder.embed(["x" * 400])
        [total] = state.usage_totals()
        assert total.prompt_tokens > 0

    def test_a_spent_budget_refuses_with_a_provider_error(self, state: StateDb) -> None:
        state.record_usage("openai", "gpt-4o", 1, 1, cost_usd=5.0)
        embedder, client = make(state, budget=5.0)
        with pytest.raises(EmbeddingBudgetError, match="monthly cloud budget"):
            embedder.embed(["anything at all"])
        assert isinstance(EmbeddingBudgetError("x"), ProviderError)
        assert not client.embeddings.calls  # nothing was sent

    def test_the_budget_counts_chat_spend_too(self, state: StateDb) -> None:
        embedder, client = make(state, budget=1.0)
        state.record_usage("openrouter", "some-chat-model", 10, 10, cost_usd=0.9999999)
        embedder.embed(["short"])  # a few tokens at $0.02/M still fit
        state.record_usage("openrouter", "some-chat-model", 10, 10, cost_usd=0.5)
        with pytest.raises(EmbeddingBudgetError):
            embedder.embed(["short"])
        assert len(client.embeddings.calls) == 1

    def test_an_unknown_price_with_a_budget_is_refused(self, state: StateDb) -> None:
        client = FakeCloudClient()
        settings = EmbeddingSettings(model="mystery-embed", provider="openai")
        embedder = CloudEmbedder(make_backend(client), settings, privacy(), state, 5.0)
        with pytest.raises(EmbeddingBudgetError, match="price of mystery-embed is unknown"):
            embedder.embed(["x"])

    def test_an_unknown_price_without_a_budget_is_fine(self, state: StateDb) -> None:
        client = FakeCloudClient()
        settings = EmbeddingSettings(model="mystery-embed", provider="openai")
        embedder = CloudEmbedder(make_backend(client), settings, privacy(), state)
        embedder.embed(["x"])
        assert state.usage_totals()[0].cost_usd == 0.0

    def test_last_months_spend_does_not_count(self, state: StateDb) -> None:
        state.record_usage("openai", "m", 1, 1, cost_usd=9.0)  # spent this month
        next_month = time.time() + 40 * 24 * 3600
        embedder = CloudEmbedder(
            make_backend(FakeCloudClient()),
            EmbeddingSettings(model=MODEL, provider="openai"),
            privacy(),
            state,
            1.0,
            clock=lambda: next_month,
        )
        embedder.embed(["fine"])

    def test_a_budget_stop_is_a_soft_failure_for_the_indexer(self) -> None:
        # The worker treats ProviderError as "wait and retry" (defer, EXIT_PROVIDER), not as a
        # per-file failure; the budget error must be that kind.
        assert issubclass(EmbeddingBudgetError, ProviderError)
        assert not issubclass(EmbeddingBudgetError, ProviderUnavailableError)


class TestErrors:
    def test_a_rejected_key_is_a_provider_error_without_the_key(self, state: StateDb) -> None:
        embedder, client = make(state)
        request = httpx.Request("POST", "https://example.invalid/v1/embeddings")
        client.embeddings.errors.append(
            openai.AuthenticationError(
                "bad key sk-test-key-0123456789",
                response=httpx.Response(401, request=request),
                body=None,
            )
        )
        with pytest.raises(ProviderError, match="API key was rejected") as caught:
            embedder.embed(["x"])
        assert "sk-test-key" not in str(caught.value)

    def test_an_unreachable_service_is_unavailable_so_retrieval_goes_keyword_only(
        self, state: StateDb
    ) -> None:
        embedder, client = make(state)
        request = httpx.Request("POST", "https://example.invalid/v1/embeddings")
        client.embeddings.errors.append(openai.APIConnectionError(request=request))
        with pytest.raises(ProviderUnavailableError):
            embedder.embed(["x"])

    def test_a_missing_key_stands_in_as_an_unavailable_backend(self, state: StateDb) -> None:
        backend = UnavailableBackend("openai", "OpenAI", "no API key stored for openai")
        embedder = CloudEmbedder(backend, EmbeddingSettings(model=MODEL, provider="openai"),
                                 privacy(), state)  # fmt: skip
        with pytest.raises(ProviderUnavailableError, match="no API key"):
            embedder.embed(["x"])
        assert backend.estimate_cost(MODEL, Usage(5)) == 0.0 and backend.has_price(MODEL)


class TestLocalEmbedderHooks:
    def test_warm_unload_and_vram_do_nothing(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder.warm_embedder(cpu=True)
        embedder.unload_embedder()
        assert embedder.resident_vram_mb() == 0
        assert not client.embeddings.calls  # a warm-up request would only cost money

    def test_identity_helpers(self, state: StateDb) -> None:
        embedder, _ = make(state)
        assert embedder.embed_model == MODEL
        assert embedder.provider_name == "openai"
        assert embedder.label == "openai"

    def test_the_cpu_hint_is_ignored(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder.embed(["x"], cpu=True)
        assert len(client.embeddings.calls) == 1


class TestTransientRetry:
    def test_a_rate_limit_is_retried_once_after_a_short_backoff(self, state: StateDb) -> None:
        embedder, client = make(state)
        sleeps: list[float] = []
        embedder._sleep = sleeps.append
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"))
        client.embeddings.errors.append(
            openai.RateLimitError("slow down", response=response, body=None)
        )
        vectors = embedder.embed(["x"], kind="doc")
        assert vectors.shape[0] == 1
        assert len(client.embeddings.calls) == 2
        assert sleeps == [0.5]

    def test_a_second_failure_is_raised(self, state: StateDb) -> None:
        embedder, client = make(state)
        embedder._sleep = lambda _s: None
        response = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"))
        client.embeddings.errors.extend(
            openai.RateLimitError("slow down", response=response, body=None) for _ in range(2)
        )
        with pytest.raises(ProviderUnavailableError):
            embedder.embed(["x"], kind="doc")
        assert len(client.embeddings.calls) == 2

    def test_a_rejected_key_is_not_retried(self, state: StateDb) -> None:
        embedder, client = make(state)
        sleeps: list[float] = []
        embedder._sleep = sleeps.append
        response = httpx.Response(401, request=httpx.Request("POST", "https://example.invalid"))
        client.embeddings.errors.append(
            openai.AuthenticationError("bad key", response=response, body=None)
        )
        with pytest.raises(ProviderError):
            embedder.embed(["x"], kind="doc")
        assert len(client.embeddings.calls) == 1
        assert sleeps == []

    def test_a_connection_failure_trips_the_breaker_so_the_retry_fails_fast(
        self, state: StateDb
    ) -> None:
        embedder, client = make(state)
        embedder._sleep = lambda _s: None
        request = httpx.Request("POST", "https://example.invalid/v1/embeddings")
        client.embeddings.errors.append(openai.APIConnectionError(request=request))
        with pytest.raises(ProviderUnreachableError, match="unreachable"):
            embedder.embed(["x"], kind="doc")
        assert len(client.embeddings.calls) == 1  # no second request to a dead network
        with pytest.raises(ProviderUnreachableError):
            embedder.embed(["y"], kind="doc")
        assert len(client.embeddings.calls) == 1
