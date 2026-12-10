"""Slow networks, outages and network switches: the OpenAI-compatible adapter and Ollama pulls."""

from collections.abc import Iterator
from typing import Any

import httpx
import ollama
import openai
import pytest
from tests.core.providers.fakes import FakeOllamaClient
from tests.core.providers.test_openai_compat import (
    KEY,
    MESSAGES,
    REQUEST,
    FakeClient,
    api_error,
    event,
)

from localdoc_finder.application.ports.providers import (
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    ProviderUnreachableError,
)
from localdoc_finder.application.settings import CloudProviderSettings
from localdoc_finder.domain.reachability import ReachabilityBreaker
from localdoc_finder.infrastructure.providers import ollama as om
from localdoc_finder.infrastructure.providers.openai_compat import OpenAICompatibleProvider

SETTINGS = CloudProviderSettings(base_url="https://openrouter.ai/api/v1", label="OpenRouter")


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class ClosableClient(FakeClient):
    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    def close(self) -> None:
        self.closed = True


def lost() -> Exception:
    return openai.APIConnectionError(request=REQUEST)


# ---------------------------------------------------------------- A: timeouts
def test_the_real_client_has_short_timeouts_and_bounded_retries() -> None:
    client = OpenAICompatibleProvider("openrouter", SETTINGS, KEY)._client
    timeout = client.timeout
    assert (timeout.connect, timeout.read, timeout.write, timeout.pool) == (5.0, 45.0, 20.0, 5.0)
    assert client.max_retries == 2


def test_real_clients_for_one_host_share_their_outage_memory() -> None:
    chat = OpenAICompatibleProvider("openrouter", SETTINGS, KEY)
    embed = OpenAICompatibleProvider("openrouter", SETTINGS, KEY)
    other = CloudProviderSettings(base_url="https://api.groq.com/openai/v1", label="Groq")
    assert chat._breaker is embed._breaker
    assert OpenAICompatibleProvider("groq", other, KEY)._breaker is not chat._breaker


# ---------------------------------------------------------------- B: stream
class ClosableStream:
    def __init__(self, events: list[Any], error: Exception | None = None) -> None:
        self._events = events
        self._error = error
        self.closed = False

    def __iter__(self) -> Iterator[Any]:
        yield from self._events
        if self._error:
            raise self._error

    def close(self) -> None:
        self.closed = True


def provider_streaming(stream: ClosableStream) -> OpenAICompatibleProvider:
    client = FakeClient()
    client.completions.create = lambda **kw: stream  # type: ignore[method-assign]
    return OpenAICompatibleProvider("openrouter", SETTINGS, KEY, client=client)


def test_the_stream_is_closed_when_it_ends_or_the_reader_stops() -> None:
    done = ClosableStream([event("a"), event(None, usage=None)])
    list(provider_streaming(done).stream_chat(MESSAGES, "m"))
    assert done.closed

    early = ClosableStream([event("a"), event("b")])
    gen = provider_streaming(early).stream_chat(MESSAGES, "m")
    next(gen)
    gen.close()
    assert early.closed


def test_a_drop_after_partial_text_says_the_connection_was_lost_mid_answer() -> None:
    stream = ClosableStream([event("par"), event("tial")], error=lost())
    provider = provider_streaming(stream)
    seen: list[str] = []
    with pytest.raises(ProviderUnavailableError, match="lost mid-answer") as info:
        for chunk in provider.stream_chat(MESSAGES, "m"):
            seen.append(chunk.text)
    assert seen == ["par", "tial"]
    assert "kept" in str(info.value)
    assert stream.closed


def test_a_drop_before_any_text_keeps_the_plain_message() -> None:
    provider = provider_streaming(ClosableStream([], error=lost()))
    with pytest.raises(ProviderUnavailableError) as info:
        list(provider.stream_chat(MESSAGES, "m"))
    assert "mid-answer" not in str(info.value)


# ---------------------------------------------------------------- C: breaker
def breaker_provider(clock: Clock) -> tuple[OpenAICompatibleProvider, FakeClient]:
    client = FakeClient()
    breaker = ReachabilityBreaker(clock, cooldown_seconds=30)
    return OpenAICompatibleProvider("openrouter", SETTINGS, KEY, client, breaker=breaker), client


def test_after_a_connection_failure_calls_fail_fast_for_the_cooldown() -> None:
    clock = Clock()
    provider, client = breaker_provider(clock)
    client.completions.errors = [lost()]
    with pytest.raises(ProviderUnavailableError):
        list(provider.stream_chat(MESSAGES, "m"))
    assert len(client.completions.calls) == 1

    clock.now = 10
    with pytest.raises(ProviderUnreachableError, match=r"OpenRouter unreachable, retrying in 20s"):
        list(provider.stream_chat(MESSAGES, "m"))
    with pytest.raises(ProviderUnreachableError):
        provider.embed("e", ["x"])
    with pytest.raises(ProviderUnreachableError):
        provider.list_models()
    assert len(client.completions.calls) == 1  # nothing touched the network


def test_a_success_after_the_cooldown_clears_the_outage() -> None:
    clock = Clock()
    provider, client = breaker_provider(clock)
    client.completions.errors = [lost()]
    with pytest.raises(ProviderUnavailableError):
        provider.chat_json(MESSAGES, "m", {})
    clock.now = 31
    client.completions.stream_events = [event("ok")]
    assert next(iter(provider.stream_chat(MESSAGES, "m"))).text == "ok"
    assert provider.chat_json(MESSAGES, "m", {}).data == {"ok": True}  # no cooldown left


@pytest.mark.parametrize(
    "error",
    [
        api_error(openai.AuthenticationError, 401),
        api_error(openai.NotFoundError, 404),
        api_error(openai.RateLimitError, 429),
        api_error(openai.BadRequestError, 400, "bad"),
    ],
)
def test_an_http_answer_never_marks_the_provider_down(error: Exception) -> None:
    provider, client = breaker_provider(Clock())
    client.completions.errors = [error]
    with pytest.raises(ProviderError):
        provider.chat_json(MESSAGES, "m", {})
    assert provider.chat_json(MESSAGES, "m", {}).data == {"ok": True}


def test_a_timeout_counts_as_unreachable() -> None:
    provider, client = breaker_provider(Clock())
    client.completions.errors = [openai.APITimeoutError(request=REQUEST)]
    with pytest.raises(ProviderUnavailableError):
        provider.chat_json(MESSAGES, "m", {})
    with pytest.raises(ProviderUnreachableError):
        provider.chat_json(MESSAGES, "m", {})


# ---------------------------------------------------------------- D: client rebuild
def test_a_connection_failure_swaps_in_a_fresh_client_and_closes_the_old_one() -> None:
    old, fresh = ClosableClient(), ClosableClient()
    provider = OpenAICompatibleProvider(
        "openrouter",
        SETTINGS,
        KEY,
        old,
        client_factory=lambda: fresh,
        breaker=ReachabilityBreaker(Clock()),
    )
    old.completions.errors = [lost()]
    with pytest.raises(ProviderUnavailableError):
        provider.chat_json(MESSAGES, "m", {})
    assert old.closed
    assert provider._client is fresh


def test_an_http_error_keeps_the_client() -> None:
    old = ClosableClient()
    provider = OpenAICompatibleProvider(
        "openrouter", SETTINGS, KEY, old, client_factory=ClosableClient
    )
    old.completions.errors = [api_error(openai.RateLimitError, 429)]
    with pytest.raises(ProviderUnavailableError):
        provider.chat_json(MESSAGES, "m", {})
    assert provider._client is old
    assert not old.closed


# ---------------------------------------------------------------- F: ollama pull
class DroppingPull(FakeOllamaClient):
    """``pull`` that dies mid-stream the first ``drops`` times, then completes."""

    def __init__(self, errors: list[Exception]) -> None:
        super().__init__()
        self.errors = errors
        self.opened = 0

    def pull(self, name: str, stream: bool = False) -> Iterator[ollama.ProgressResponse]:
        self.opened += 1
        yield ollama.ProgressResponse(status="pulling", completed=10 * self.opened, total=100)
        if self.errors:
            raise self.errors.pop(0)
        yield ollama.ProgressResponse(status="success", completed=100, total=100)


def pull_provider(client: FakeOllamaClient, sleeps: list[float]) -> om.OllamaProvider:
    return om.OllamaProvider(client=client, sleep=sleeps.append)


def test_a_dropped_pull_is_reopened_and_progress_continues() -> None:
    client = DroppingPull([httpx.ReadError("reset"), httpx.RemoteProtocolError("cut")])
    sleeps: list[float] = []
    steps = list(pull_provider(client, sleeps).pull("m"))
    assert [s.status for s in steps] == ["pulling", "pulling", "pulling", "success"]
    assert client.opened == 3
    assert sleeps == [2.0, 5.0]


def test_a_pull_gives_up_after_three_retries_as_unavailable() -> None:
    client = DroppingPull([httpx.ReadError("reset") for _ in range(4)])
    sleeps: list[float] = []
    with pytest.raises(ProviderUnavailableError, match="interrupted"):
        list(pull_provider(client, sleeps).pull("m"))
    assert client.opened == 4
    assert sleeps == [2.0, 5.0, 10.0]


def test_a_pull_error_from_the_server_is_translated_not_retried() -> None:
    sleeps: list[float] = []
    missing = DroppingPull([ollama.ResponseError("not found", 404)])
    with pytest.raises(ModelNotFoundError):
        list(pull_provider(missing, sleeps).pull("m"))
    refused = DroppingPull([ollama.ResponseError("no space", 400)])
    with pytest.raises(ProviderError) as info:
        list(pull_provider(refused, sleeps).pull("m"))
    assert not isinstance(info.value, ProviderUnavailableError)
    assert sleeps == [] and refused.opened == 1


def test_a_server_error_mid_pull_is_retried() -> None:
    client = DroppingPull([ollama.ResponseError("busy", 503)])
    steps = list(pull_provider(client, []).pull("m"))
    assert steps[-1].status == "success"
