"""A fake OpenAI client for the cloud embedder: records exactly what would leave the machine."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from tests.core.fakes import text_vector

from localdoc_finder.application.settings import CloudProviderSettings
from localdoc_finder.infrastructure.providers.openai_compat import OpenAICompatibleProvider

NATIVE_DIM = 16


class FakeEmbeddings:
    """``client.embeddings``: one vector per input, a hashed bag of words unless told otherwise."""

    def __init__(self, dim: int = NATIVE_DIM) -> None:
        self.dim = dim
        self.calls: list[dict[str, Any]] = []
        self.errors: list[Exception] = []
        self.report_usage = True
        self.vector_fn: Callable[[str], list[float]] = lambda text: [
            float(x)
            for x in text_vector(text, self.dim) * 3.0  # not unit length on purpose
        ]

    @property
    def sent_texts(self) -> list[str]:
        return [text for call in self.calls for text in call["input"]]

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        texts = kwargs["input"]
        # Reversed on purpose: the embedder must put them back in input order by ``index``.
        data = [SimpleNamespace(index=i, embedding=self.vector_fn(t)) for i, t in enumerate(texts)][
            ::-1
        ]
        usage = SimpleNamespace(prompt_tokens=sum(len(t) // 4 + 1 for t in texts))
        return SimpleNamespace(data=data, usage=usage if self.report_usage else None)


class FakeCloudClient:
    def __init__(self, dim: int = NATIVE_DIM) -> None:
        self.embeddings = FakeEmbeddings(dim)
        self.model_entries: list[SimpleNamespace] = []
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=self.model_entries))


def make_backend(
    client: FakeCloudClient,
    preset: str = "openai",
    pricing: dict[str, tuple[float, float]] | None = None,
) -> OpenAICompatibleProvider:
    settings = CloudProviderSettings(
        base_url="https://example.invalid/v1", preset=preset, pricing=pricing or {}
    )
    return OpenAICompatibleProvider("openai", settings, "sk-test-key-0123456789", client=client)
