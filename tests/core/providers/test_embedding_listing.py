"""Which models a cloud provider offers for search, apart from the chat listing."""

from types import SimpleNamespace

import pytest
from tests.core.providers.cloud_fakes import FakeCloudClient, make_backend

from localdoc_finder.application.ports.providers import CAP_COMPLETION, CAP_EMBEDDING
from localdoc_finder.domain.cloud_presets import EMBEDDING_MODEL_ID, PRESETS


def entries(*ids: str) -> list[SimpleNamespace]:
    return [SimpleNamespace(id=i) for i in ids]


def test_services_that_serve_embeddings_are_marked() -> None:
    serving = {key for key, preset in PRESETS.items() if preset.embeddings}
    assert serving == {"openai", "gemini", "mistral", "openrouter", "custom"}


@pytest.mark.parametrize(
    "model",
    ["text-embedding-3-small", "mistral-embed", "gemini-embedding-001", "bge-m3", "e5-large"],
)
def test_embedding_ids_are_recognised(model: str) -> None:
    assert EMBEDDING_MODEL_ID.search(model)


@pytest.mark.parametrize("model", ["gpt-4o-mini", "gemini-2.5-flash", "mistral-large-latest"])
def test_chat_ids_are_not(model: str) -> None:
    assert not EMBEDDING_MODEL_ID.search(model)


def test_openai_lists_its_embedding_models_while_the_chat_listing_still_hides_them() -> None:
    client = FakeCloudClient()
    client.model_entries = entries(
        "gpt-4o-mini", "text-embedding-3-small", "text-embedding-ada-002"
    )
    backend = make_backend(client, "openai")
    embedding = backend.list_embedding_models()
    assert [m.name for m in embedding] == [
        "text-embedding-3-large",  # a known default the listing did not carry
        "text-embedding-3-small",
        "text-embedding-ada-002",
    ]
    assert all(m.capabilities == {CAP_EMBEDDING} for m in embedding)
    chat = backend.list_models()
    assert [m.name for m in chat] == ["gpt-4o-mini"]
    assert all(m.capabilities == {CAP_COMPLETION} for m in chat)


def test_gemini_ids_lose_their_models_prefix() -> None:
    client = FakeCloudClient()
    client.model_entries = entries("models/gemini-2.5-flash", "models/gemini-embedding-001")
    names = [m.name for m in make_backend(client, "gemini").list_embedding_models()]
    assert names == ["gemini-embedding-001"]


def test_mistral_always_offers_its_embedder() -> None:
    client = FakeCloudClient()
    client.model_entries = entries("mistral-large-latest")
    names = [m.name for m in make_backend(client, "mistral").list_embedding_models()]
    assert names == ["mistral-embed"]


def test_a_service_without_embeddings_lists_none_and_asks_nothing() -> None:
    client = FakeCloudClient()
    client.model_entries = entries("claude-sonnet", "my-embed-model")
    backend = make_backend(client, "anthropic")
    assert backend.list_embedding_models() == []


def test_a_custom_endpoint_lists_what_looks_like_an_embedder() -> None:
    client = FakeCloudClient()
    client.model_entries = entries("llama-3", "nomic-embed-text-v1.5")
    names = [m.name for m in make_backend(client, "custom").list_embedding_models()]
    assert names == ["nomic-embed-text-v1.5"]


def test_known_embedding_prices_seed_the_pricing_and_the_users_price_wins() -> None:
    backend = make_backend(FakeCloudClient(), "openai")
    assert backend.price("text-embedding-3-small") == (0.02, 0.0)
    custom = make_backend(
        FakeCloudClient(), "openai", pricing={"text-embedding-3-small": (0.5, 0.0)}
    )
    assert custom.price("text-embedding-3-small") == (0.5, 0.0)
