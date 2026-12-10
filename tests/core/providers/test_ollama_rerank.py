from typing import Any

import ollama
import pytest
from ollama._types import Logprob, TokenLogprob

from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.search.rerank import Reranker
from localdoc_finder.infrastructure.providers.ollama_rerank import (
    MAX_TEXT_CHARS,
    SYSTEM_PROMPT,
    LogprobReranker,
)


class Client:
    """Fake ollama client: replies with the verdict logprobs chosen per document."""

    def __init__(self, verdicts: dict[str, bool] | None = None) -> None:
        self.verdicts = verdicts or {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.failures: list[BaseException] = []

    def chat(self, **kwargs: Any) -> ollama.ChatResponse:
        self.calls.append(("chat", kwargs))
        if self.failures:
            raise self.failures.pop(0)
        document = kwargs["messages"][1]["content"].split("Document: ", 1)[1]
        yes = self.verdicts.get(document, False)
        tops = [("Yes", -0.0 if yes else -9.0), ("No", -6.0 if yes else -0.0)]
        return ollama.ChatResponse(
            message=ollama.Message(role="assistant", content="Yes" if yes else "No"),
            logprobs=[
                Logprob(
                    token="Yes", logprob=0.0,
                    top_logprobs=[TokenLogprob(token=t, logprob=lp) for t, lp in tops],
                )
            ],
        )  # fmt: skip

    def generate(self, **kwargs: Any) -> None:
        self.calls.append(("generate", kwargs))


def make(client: Client, **kw: Any) -> LogprobReranker:
    return LogprobReranker(client, "llama3.2", budget_seconds=kw.pop("budget_seconds", 10), **kw)


def test_scores_each_text_from_the_verdict_logprobs() -> None:
    client = Client({"good": True})
    scores = make(client).score("find it", ["good", "bad"])
    assert scores[0] > 0.99
    assert scores[1] < 0.01


def test_request_shape() -> None:
    client = Client()
    make(client).score("the query", ["x" * (MAX_TEXT_CHARS + 500)])
    kind, call = client.calls[0]
    assert kind == "chat"
    assert call["model"] == "llama3.2"
    assert call["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    user = call["messages"][1]["content"]
    assert user.startswith("Query: the query\nDocument: x")
    assert len(user.split("Document: ", 1)[1]) == MAX_TEXT_CHARS
    assert call["logprobs"] is True and call["top_logprobs"] == 5
    assert call["options"]["num_predict"] == 1 and call["options"]["temperature"] == 0
    assert "num_gpu" not in call["options"]


def test_cpu_flag_keeps_the_gpu_free() -> None:
    client = Client()
    make(client).score("q", ["a"], cpu=True)
    assert client.calls[0][1]["options"]["num_gpu"] == 0


def test_only_the_last_call_releases_the_model() -> None:
    client = Client()
    make(client).score("q", ["a", "b", "c"])
    keep = [c["keep_alive"] for kind, c in client.calls if kind == "chat"]
    assert keep[:2] != [0, 0] and keep[-1] == 0
    assert 0 not in keep[:2]


def test_failure_raises_provider_error_and_unloads() -> None:
    client = Client()
    client.failures = [ConnectionError("down")]
    with pytest.raises(ProviderError):
        make(client).score("q", ["a", "b"])
    assert client.calls[-1] == ("generate", {"model": "llama3.2", "prompt": "", "keep_alive": 0})


def test_budget_is_enforced_and_the_model_is_unloaded() -> None:
    ticks = iter([10.0, 99.0, 100.0])  # budget starts after the first call (at 10.0)
    client = Client()
    with pytest.raises(ProviderError, match="budget"):
        make(client, budget_seconds=5, clock=lambda: next(ticks)).score("q", ["a", "b", "c"])
    assert sum(k == "chat" for k, _ in client.calls) == 1
    assert client.calls[-1][0] == "generate"


def test_response_without_logprobs_is_an_error() -> None:
    class Bare(Client):
        def chat(self, **kwargs: Any) -> ollama.ChatResponse:
            self.calls.append(("chat", kwargs))
            return ollama.ChatResponse(message=ollama.Message(role="assistant", content="Yes"))

    with pytest.raises(ProviderError, match="log-probabilities"):
        make(Bare()).score("q", ["a"])


def test_implements_the_protocol() -> None:
    reranker: Reranker = make(Client())
    assert reranker.score("q", []) == []


def test_a_read_timeout_becomes_a_provider_error_and_keeps_the_order() -> None:
    import httpx

    from localdoc_finder.application.search.rerank import rerank_candidates
    from localdoc_finder.application.search.retrieval import Candidate
    from localdoc_finder.application.settings import SearchSettings

    client = Client()
    client.failures = [httpx.ReadTimeout("slow")]
    found = [Candidate({"text": "a"}, 1.0), Candidate({"text": "b"}, 0.5)]
    cfg = SearchSettings(rerank=True)
    assert rerank_candidates(make(client), cfg, "q", found) == found
    assert client.calls[-1][0] == "generate"  # and the model is released
