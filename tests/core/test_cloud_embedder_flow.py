"""A search index built and queried through a cloud embedder, end to end with fakes.

Covers what the cloud embedder must never do (send an ID or a never-send file), how its index is
identified (so local indexes never rebuild and a provider switch does), and how every front-end
degrades (budget spent, no key, MCP) to keyword search instead of failing.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from tests.core.fakes import DIM, FakeEmbedder, text_vector
from tests.core.providers.cloud_fakes import NATIVE_DIM, FakeCloudClient, make_backend
from tests.core.test_worker import FakeGate, Unloader

from localdoc_finder.application.doctypes.base import PROTOTYPE_TEXTS, DocTypeClassifierSet
from localdoc_finder.application.extraction.base import ExtractContext, ExtractorSet
from localdoc_finder.application.indexing.indexer import Indexer
from localdoc_finder.application.ports.providers import ProviderError, ProviderUnavailableError
from localdoc_finder.application.ports.store import (
    CHUNKS,
    DOCUMENTS,
    EMBEDDER_APPROVED_KEY,
    ModelMismatchError,
)
from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.projects import Projects
from localdoc_finder.application.scope import ScopePolicy
from localdoc_finder.application.settings import (
    CloudProviderSettings,
    CloudSettings,
    EmbeddingSettings,
    PowerSettings,
    PrivacySettings,
    ScopeSettings,
    Settings,
    StorageSettings,
)
from localdoc_finder.application.skills.search import SearchSkill
from localdoc_finder.entrypoints import runtime, worker
from localdoc_finder.entrypoints.worker import WorkerOptions, WorkerParts, run_worker
from localdoc_finder.infrastructure.providers import openai_compat
from localdoc_finder.infrastructure.providers.cloud_embed import CloudEmbedder, EmbeddingBudgetError
from localdoc_finder.infrastructure.secrets import MemoryKeyStore
from localdoc_finder.infrastructure.store.lance import LanceStore
from localdoc_finder.infrastructure.store.sqlite import StateDb

MODEL = "text-embedding-3-small"
IDENTITY = f"openai:{MODEL}"
PAYMENTS = "# Plan\n\nRetry failed payments with exponential backoff.\n" * 3
PRIVATE = "# Private\n\nsecretwombat strategy for the payments launch.\n" * 3
LEAKY = "# Notes\n\nRetry failed payments. Passport No: K1234567 and SSN: 123-45-6789 on file.\n"
SSN = "123-45-6789"


def cloud_settings(
    scope: ScopeSettings, data_dir: Path, *, budget: float | None = None, **embedding: str
) -> Settings:
    provider = CloudProviderSettings(base_url="https://x.invalid/v1", preset="openai")
    return Settings(
        scope=scope,
        storage=StorageSettings(data_dir=data_dir),
        embedding=EmbeddingSettings(**{"model": MODEL, "provider": "openai", **embedding}),
        cloud=CloudSettings(
            providers={"openai": provider, "other": provider}, monthly_budget_usd=budget
        ),
        privacy=PrivacySettings(never_send_globs=("**/private/**",)),
    )


@dataclass
class CloudWorld:
    root: Path
    settings: Settings
    state: StateDb
    keys: MemoryKeyStore
    client: FakeCloudClient
    scope: ScopePolicy
    privacy: PrivacyFilter
    embedder: CloudEmbedder
    store: LanceStore
    indexer: Indexer

    def write(self, rel: str, text: str) -> str:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return str(path)

    def parts(self) -> WorkerParts:
        return WorkerParts(
            settings=self.settings,
            state=self.state,
            store=self.store,
            embedder=self.embedder,
            extractors=self.indexer.extractors,
            projects=self.indexer.projects,
            scope=self.scope,
            classifier=self.indexer.classifier,
            gate=FakeGate(),
            unload=Unloader(),
            withhold=self.privacy.is_never_send,
        )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> FakeCloudClient:
    fake = FakeCloudClient()
    monkeypatch.setattr(openai_compat, "OpenAICompatibleProvider", lambda *_a: make_backend(fake))
    return fake


def build_world(tmp_path: Path, scope_settings: ScopeSettings, client: FakeCloudClient) -> Iterator:  # type: ignore[type-arg]
    root = tmp_path / "work"
    root.mkdir()
    data_dir = tmp_path / "data"
    settings = cloud_settings(scope_settings, data_dir)
    state = StateDb(data_dir)
    keys = MemoryKeyStore({"openai": "sk-test-key-0123456789", "other": "sk-other-key-0123456789"})
    scope = ScopePolicy(scope_settings, blocked_roots=[data_dir])
    privacy = PrivacyFilter(settings.privacy, scope)
    embedder = runtime.build_embedder(settings, state, keys, privacy=privacy)
    assert isinstance(embedder, CloudEmbedder)
    store = runtime.open_store(settings, state, embedder)
    indexer = Indexer(
        settings,
        state,
        store,
        embedder,
        extractors=ExtractorSet(ExtractContext(scope, scope_settings, chunking=settings.chunking)),
        projects=Projects(scope, scope_settings, roots=[root]),
        scope=scope,
        classifier=DocTypeClassifierSet(settings.doctypes, scope_settings),
        withhold=privacy.is_never_send,
    )
    yield CloudWorld(root, settings, state, keys, client, scope, privacy, embedder, store, indexer)
    state.close()


@pytest.fixture
def world(
    tmp_path: Path, scope_settings: ScopeSettings, client: FakeCloudClient
) -> Iterator[CloudWorld]:
    yield from build_world(tmp_path, scope_settings, client)


# --------------------------------------------------------------------------- identity
class TestIndexIdentity:
    def test_a_cloud_index_is_recorded_with_its_provider(self, world: CloudWorld) -> None:
        assert world.store.model_id == IDENTITY
        assert world.state.get_meta("model_id") == IDENTITY
        assert world.state.get_meta("dim") == str(NATIVE_DIM)
        assert world.embedder.identity == IDENTITY

    def test_the_dimension_is_probed_once_and_remembered(self, world: CloudWorld) -> None:
        assert len(world.client.embeddings.calls) == 1
        again = runtime.build_embedder(world.settings, world.state, world.keys)
        runtime.open_store(world.settings, world.state, again)
        assert len(world.client.embeddings.calls) == 1  # the recorded dim was used

    def test_a_local_index_keeps_its_plain_model_name_and_does_not_rebuild(
        self, tmp_path: Path, scope_settings: ScopeSettings
    ) -> None:
        settings = Settings(scope=scope_settings, storage=StorageSettings(data_dir=tmp_path / "d"))
        embedder = FakeEmbedder(dim=DIM)
        with StateDb(settings.storage.data_dir) as state:
            first = runtime.open_store(settings, state, _Named(embedder, settings))
            assert state.get_meta("model_id") == settings.embedding.model  # no provider prefix
            first.replace_rows(
                [], [{**_row(), "vector": text_vector("a", DIM)}]
            )  # something to lose if it rebuilt
            again = runtime.open_store(settings, state, _Named(embedder, settings))
            assert again.count(CHUNKS) == 1

    def test_switching_provider_needs_approval_and_then_rebuilds(self, world: CloudWorld) -> None:
        world.indexer.index_paths([world.write("a.md", PAYMENTS)])
        assert world.store.count(CHUNKS) > 0
        other = world.settings.model_copy(
            update={"embedding": world.settings.embedding.model_copy(update={"provider": "other"})}
        )
        embedder = runtime.build_embedder(other, world.state, world.keys)
        with pytest.raises(ModelMismatchError):
            runtime.open_store(other, world.state, embedder)
        world.state.set_meta(EMBEDDER_APPROVED_KEY, other.embedding.identity)
        rebuilt = runtime.open_store(other, world.state, embedder)
        assert rebuilt.count(CHUNKS) == 0
        assert world.state.get_meta("model_id") == f"other:{MODEL}"
        assert world.state.get_meta(EMBEDDER_APPROVED_KEY) is None  # one rebuild per approval

    def test_an_approval_for_the_bare_model_name_does_not_cover_a_cloud_switch(
        self, world: CloudWorld
    ) -> None:
        world.state.set_meta(EMBEDDER_APPROVED_KEY, MODEL)  # approves local use of that name only
        other = world.settings.model_copy(
            update={"embedding": world.settings.embedding.model_copy(update={"provider": "other"})}
        )
        embedder = runtime.build_embedder(other, world.state, world.keys)
        with pytest.raises(ModelMismatchError):
            runtime.open_store(other, world.state, embedder)

    def test_prototypes_are_cached_per_identity(self, world: CloudWorld) -> None:
        runtime.load_prototypes(world.state, world.embedder)
        calls = len(world.client.embeddings.calls)
        runtime.load_prototypes(world.state, world.embedder)
        assert len(world.client.embeddings.calls) == calls
        local = _Named(FakeEmbedder(dim=NATIVE_DIM), world.settings, identity=MODEL)
        vectors = runtime.load_prototypes(world.state, local)  # same model name, other identity
        assert set(vectors) == set(PROTOTYPE_TEXTS) and local.inner.calls


class _Named:
    """A fake embedder with an identity, as the real ones have."""

    def __init__(
        self, inner: FakeEmbedder, settings: Settings, identity: str | None = None
    ) -> None:
        self.inner = inner
        self.identity = identity or settings.embedding.identity
        self.embed_model = settings.embedding.model
        self.dim = inner.dim

    def embed(self, texts: list[str], kind: str = "doc", **_kw: object) -> np.ndarray:
        return self.inner.embed(texts, kind=kind)  # type: ignore[arg-type]


def _row() -> dict[str, object]:
    return {
        "text": "t", "path": "p", "project": "", "kind": "doc", "source": "", "ext": "",
        "symbol": "", "start_line": 0, "end_line": 0, "page": 0, "chunk_hash": "h",
        "model_id": "m", "mtime": 0, "content_chars": 50, "name": "p", "search_text": "t",
    }  # fmt: skip


# --------------------------------------------------------------------------- privacy
class TestWhatIsSent:
    def test_an_id_number_in_a_chunk_never_reaches_the_client(self, world: CloudWorld) -> None:
        world.indexer.index_paths([world.write("notes.md", LEAKY)])
        sent = world.client.embeddings.sent_texts
        assert any("payments" in text for text in sent)
        assert all(SSN not in text and "K1234567" not in text for text in sent)

    def test_never_send_files_are_not_embedded_but_stay_keyword_searchable(
        self, world: CloudWorld
    ) -> None:
        private = world.write("private/plan.md", PRIVATE)
        public = world.write("docs/plan.md", PAYMENTS)
        world.indexer.index_paths([public, private])
        world.store.maintain()
        assert all("secretwombat" not in t for t in world.client.embeddings.sent_texts)
        assert any("exponential" in t for t in world.client.embeddings.sent_texts)
        assert world.indexer.stats.withheld == 1
        keyword = world.store.fts_search(CHUNKS, "secretwombat", ["path"])
        assert keyword and all("private" in r["path"].lower() for r in keyword)
        query = text_vector("secretwombat strategy payments launch", NATIVE_DIM)
        found = world.store.vector_search(CHUNKS, query, ["path"], "", 50, min_content_chars=0)
        assert all("private" not in r["path"].lower() for r in found)

    def test_a_withheld_chunk_has_no_vector_and_cannot_poison_identical_text(
        self, world: CloudWorld
    ) -> None:
        private = world.write("private/plan.md", PRIVATE)
        copy = world.write("docs/copy.md", PRIVATE)  # the same text outside the private folder
        world.indexer.index_paths([private])
        before = len(world.client.embeddings.sent_texts)
        world.indexer.index_paths([copy])
        assert len(world.client.embeddings.sent_texts) > before  # embedded: not a stale zero
        rows = world.store.scan(CHUNKS, ["path", "vector", "content_chars"], "", 100)
        by_name = {Path(r["path"]).parent.name: r for r in rows}
        assert not np.any(by_name["private"]["vector"])
        assert by_name["private"]["content_chars"] == 0
        assert np.any(by_name["docs"]["vector"])

    def test_a_withheld_document_still_gets_a_row_for_match_and_classification(
        self, world: CloudWorld
    ) -> None:
        private = world.write("private/plan.md", PRIVATE)
        world.indexer.index_paths([private])
        docs = world.store.scan(DOCUMENTS, ["path", "doc_vector"], "", 10)
        assert len(docs) == 1 and not np.any(docs[0]["doc_vector"])

    def test_a_blocked_document_type_is_withheld_by_its_rules_only_type(
        self, world: CloudWorld
    ) -> None:
        privacy = PrivacyFilter(
            PrivacySettings(never_send_doc_types=frozenset({"invoice"})), world.scope
        )
        world.indexer.withhold = privacy.is_never_send
        bill = world.write("invoice-0042.txt", "Invoice number 42\nAmount due: 99\nTotal: 99\n")
        world.indexer.index_paths([bill, world.write("a.md", PAYMENTS)])
        assert world.indexer.stats.withheld == 1
        assert all("Amount due" not in t for t in world.client.embeddings.sent_texts)

    def test_a_local_embedder_withholds_nothing(self, env, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
        assert env.indexer.withhold is None  # the rules only guard what leaves the machine


# --------------------------------------------------------------------------- degradation
class TestBudgetAndOutages:
    def spent(self, world: CloudWorld) -> Settings:
        world.state.record_usage("openai", "gpt", 1, 1, cost_usd=5.0)
        cloud = world.settings.cloud.model_copy(update={"monthly_budget_usd": 1.0})
        return world.settings.model_copy(update={"cloud": cloud})

    def test_indexing_stops_softly_when_the_budget_is_spent_and_resumes_after(
        self, world: CloudWorld
    ) -> None:
        path = world.write("a.md", PAYMENTS)
        world.state.enqueue(path, delay=0)
        spent = self.spent(world)
        parts = world.parts()
        parts.embedder = runtime.build_embedder(spent, world.state, world.keys)
        parts.settings = spent
        before = len(world.client.embeddings.calls)
        assert run_worker(parts, WorkerOptions(now=True)) == worker.EXIT_PROVIDER
        assert len(world.client.embeddings.calls) == before  # nothing was sent
        assert world.state.queue_size() == 1  # kept, to resume later
        assert world.state.manifest_get(path) is None  # and not marked failed
        assert run_worker(world.parts(), WorkerOptions(now=True)) == 0  # budget lifted
        assert world.state.queue_size() == 0
        assert world.store.count(CHUNKS) > 0

    def test_search_falls_back_to_keywords_when_the_budget_is_spent(
        self, world: CloudWorld
    ) -> None:
        world.indexer.index_paths([world.write("a.md", PAYMENTS)])
        world.store.maintain()
        spent = self.spent(world)
        ctx = runtime.build_skill_context(spent, world.state, keys=world.keys)
        ctx.power = _ac()
        calls = len(world.client.embeddings.calls)
        results = SearchSkill(ctx).search("exponential backoff")
        assert results and results[0].path.endswith("a.md")
        assert len(world.client.embeddings.calls) == calls  # the query was not sent

    def test_a_missing_key_gives_keyword_search_and_a_clear_indexing_error(
        self, world: CloudWorld
    ) -> None:
        world.indexer.index_paths([world.write("a.md", PAYMENTS)])
        world.store.maintain()
        no_key = MemoryKeyStore()
        ctx = runtime.build_skill_context(world.settings, world.state, keys=no_key)
        ctx.power = _ac()
        assert SearchSkill(ctx).search("exponential backoff")
        embedder = runtime.build_embedder(world.settings, world.state, no_key)
        with pytest.raises(ProviderUnavailableError, match="ldf keys set openai"):
            embedder.embed(["x"])

    def test_the_budget_error_is_the_kind_the_worker_waits_out(self) -> None:
        assert issubclass(EmbeddingBudgetError, ProviderError)


# --------------------------------------------------------------------------- front-ends
class TestFrontEnds:
    def test_the_app_and_cli_embed_queries_in_the_cloud_masked(self, world: CloudWorld) -> None:
        world.indexer.index_paths([world.write("a.md", PAYMENTS)])
        world.store.maintain()
        ctx = runtime.build_skill_context(world.settings, world.state, keys=world.keys)
        ctx.power = _ac()
        assert isinstance(ctx.embedder, CloudEmbedder)
        calls = len(world.client.embeddings.calls)
        SearchSkill(ctx).search(f"exponential backoff {SSN}")
        sent = world.client.embeddings.sent_texts[-1]
        assert len(world.client.embeddings.calls) == calls + 1
        assert SSN not in sent

    def test_mcp_searches_a_cloud_built_index_by_keyword_and_sends_nothing(
        self, world: CloudWorld
    ) -> None:
        world.indexer.index_paths([world.write("a.md", PAYMENTS)])
        world.store.maintain()
        calls = len(world.client.embeddings.calls)
        ctx = runtime.build_skill_context(
            world.settings, world.state, keys=world.keys, owner="mcp", allow_cloud=False
        )
        ctx.power = _ac()
        results = SearchSkill(ctx).search("exponential backoff")
        assert results and results[0].path.endswith("a.md")
        assert len(world.client.embeddings.calls) == calls
        with pytest.raises(ProviderUnavailableError, match="never sends anything"):
            ctx.embedder.embed(["anything"], kind="query")
        assert len(world.client.embeddings.calls) == calls


def test_warming_the_search_popup_sends_nothing_to_the_cloud(world: CloudWorld) -> None:
    ctx = runtime.build_skill_context(world.settings, world.state, keys=world.keys)
    ctx.power = _ac()
    calls = len(world.client.embeddings.calls)
    SearchSkill(ctx).warm()
    assert len(world.client.embeddings.calls) == calls


def _ac() -> PowerGate:
    gate = PowerGate(PowerSettings(), probe=lambda: True)
    gate.update()
    return gate
