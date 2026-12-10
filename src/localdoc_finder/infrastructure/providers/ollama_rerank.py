"""Pointwise reranker on a small instruct model served by Ollama.

Each text is judged in one request that allows a single reply token; the log-probabilities of
"yes" and "no" for that token give a smooth 0..1 score. (The dedicated Qwen3 reranker GGUFs
return identical log-probabilities for every token in current Ollama builds, so a plain
instruct model is used instead.)
"""

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import ollama

from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.search.rerank import yes_no_score

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "Judge if the Document answers the Query. Reply only yes or no."
MAX_TEXT_CHARS = 1500  # a chunk is judged on its start; longer text only slows the call
TOP_LOGPROBS = 5
NUM_CTX = 2048  # query + one capped chunk
_CALL_ERRORS = (ollama.ResponseError, httpx.HTTPError, ConnectionError, TimeoutError)
CONNECT_TIMEOUT_SECONDS = 5.0
MODEL_LOAD_ALLOWANCE_SECONDS = 60.0  # a cold model loads inside the first request


def build_client(host: str | None, budget_seconds: float) -> ollama.Client:
    """A client of its own, so one hung request cannot outlast the budget (the shared client
    waits up to ten minutes)."""
    read = budget_seconds + MODEL_LOAD_ALLOWANCE_SECONDS
    return ollama.Client(host=host, timeout=httpx.Timeout(read, connect=CONNECT_TIMEOUT_SECONDS))


BATCH_KEEP_ALIVE = "30s"  # between calls of one batch; the last call frees the model


class LogprobReranker:
    """``Reranker`` backed by an Ollama chat model; ``client`` is an ``ollama.Client``."""

    def __init__(
        self,
        client: Any,  # noqa: ANN401  # ollama.Client or a test double
        model: str,
        *,
        budget_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._model = model
        self._budget = budget_seconds
        self._clock = clock

    def score(self, query: str, texts: Sequence[str], *, cpu: bool = False) -> list[float]:
        """Scores in order. Raises ``ProviderError`` on a failed call or an exhausted budget.

        The budget starts once the first call has returned: loading the model is a one-off cost
        that is not the batch's fault. The model is released after the last call, also when the
        batch fails part-way.
        """
        deadline: float | None = None
        scores: list[float] = []
        try:
            for index, text in enumerate(texts):
                if deadline is not None and self._clock() > deadline:
                    raise ProviderError(f"rerank budget of {self._budget:g}s used up")
                last = index == len(texts) - 1
                scores.append(self._judge(query, text, cpu, 0 if last else BATCH_KEEP_ALIVE))
                if deadline is None:
                    deadline = self._clock() + self._budget
        except ProviderError:
            self._release(cpu)
            raise
        return scores

    def _judge(self, query: str, text: str, cpu: bool, keep_alive: str | int) -> float:
        options: dict[str, Any] = {"num_predict": 1, "temperature": 0, "num_ctx": NUM_CTX}
        if cpu:
            options["num_gpu"] = 0
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Query: {query}\nDocument: {text[:MAX_TEXT_CHARS]}",
                    },
                ],
                options=options,
                keep_alive=keep_alive,
                logprobs=True,
                top_logprobs=TOP_LOGPROBS,
            )
        except _CALL_ERRORS as exc:
            raise ProviderError(f"rerank call failed: {exc}") from exc
        return yes_no_score(_top_logprobs(response))

    def _release(self, cpu: bool) -> None:
        try:
            self._client.generate(model=self._model, prompt="", keep_alive=0)
        except _CALL_ERRORS:  # best effort; the keep_alive expires on its own
            logger.debug("rerank: unload of %s failed", self._model, exc_info=True)


def _top_logprobs(response: Any) -> list[tuple[str, float]]:  # noqa: ANN401  # ollama response
    entries = response.get("logprobs") if hasattr(response, "get") else None
    if not entries:
        raise ProviderError("the model returned no log-probabilities")
    return [(str(t["token"]), float(t["logprob"])) for t in _items(entries[0], "top_logprobs")]


def _items(entry: Any, key: str) -> list[Any]:  # noqa: ANN401  # object or mapping
    value = entry.get(key) if hasattr(entry, "get") else getattr(entry, key, None)
    return list(value or [])
