"""Against a real Ollama server: embedding works and the model leaves memory afterwards.

Skipped unless Ollama answers on the default host and the default embedding model is pulled.
"""

import numpy as np
import pytest

from localdoc_finder.application.settings import EmbeddingSettings
from localdoc_finder.domain.model_names import same_model
from localdoc_finder.infrastructure.providers.ollama import OllamaProvider

pytestmark = pytest.mark.ollama


@pytest.fixture
def provider() -> OllamaProvider:
    live = OllamaProvider(EmbeddingSettings())
    try:
        names = [model.name for model in live.list_models()]
    except Exception as exc:  # any connection failure means "no server": skip
        pytest.skip(f"Ollama is not reachable: {exc}")
    if not any(same_model(name, live.embed_model) for name in names):
        pytest.skip(f"{live.embed_model} is not pulled")
    return live


def test_a_query_embeds_to_a_unit_vector_of_the_configured_size(provider: OllamaProvider) -> None:
    vector = provider.embed_query("quarterly report for the finance team")
    assert vector.shape == (provider.dim,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-3)


def test_the_embedder_is_unloaded_after_work(provider: OllamaProvider) -> None:
    provider.embed_query("warm the model up")
    provider.unload_embedder()
    assert not any(same_model(name, provider.embed_model) for name in provider.loaded_models())
