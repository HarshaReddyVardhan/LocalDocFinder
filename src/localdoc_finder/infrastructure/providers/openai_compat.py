"""One adapter for every OpenAI-compatible API: OpenAI, OpenRouter, LM Studio, vLLM, Groq, ...

Only ``base_url`` and an API key differ (OpenRouter: ``https://openrouter.ai/api/v1``). Keys
come from the credential store and are scrubbed from every error message.
"""

import json
import logging
import threading
from collections.abc import Callable, Iterator
from typing import Any, TypeAlias

import openai
from openai import OpenAI

from localdoc_finder.application.ports.providers import (
    CAP_COMPLETION,
    CAP_EMBEDDING,
    ChatChunk,
    ChatOptions,
    EmbeddingBatch,
    InvalidJsonError,
    JsonResult,
    Message,
    ModelInfo,
    ModelNotFoundError,
    ProviderError,
    ProviderUnavailableError,
    ProviderUnreachableError,
    Usage,
)
from localdoc_finder.application.settings import CloudProviderSettings
from localdoc_finder.domain.cloud_presets import EMBEDDING_MODEL_ID, ProviderPreset, preset_for
from localdoc_finder.domain.reachability import ReachabilityBreaker
from localdoc_finder.infrastructure.secrets import scrub

logger = logging.getLogger(__name__)

ClientLike: TypeAlias = Any  # openai.OpenAI or a test double
_PER_MILLION = 1_000_000

# A stalled socket (Wi-Fi change, VPN switch) must fail in seconds, not the SDK's ten minutes, so
# the local fallback can take over. The read timeout is per chunk, so a long answer is fine.
_CONNECT_TIMEOUT_SECONDS = 5.0
_READ_TIMEOUT_SECONDS = 45.0
_WRITE_TIMEOUT_SECONDS = 20.0
_POOL_TIMEOUT_SECONDS = 5.0
# A JSON reply is not streamed: the first byte comes only once the whole reply is written.
_JSON_READ_TIMEOUT_SECONDS = 180.0
_JSON_TIMEOUT = openai.Timeout(
    connect=_CONNECT_TIMEOUT_SECONDS,
    read=_JSON_READ_TIMEOUT_SECONDS,
    write=_WRITE_TIMEOUT_SECONDS,
    pool=_POOL_TIMEOUT_SECONDS,
)
_MAX_RETRIES = 2  # the SDK's own quick retries of a connection blip or 429/5xx
_LOST_MID_ANSWER = "the connection was lost mid-answer; the text received so far is kept"

_BREAKERS: dict[str, ReachabilityBreaker] = {}
_BREAKERS_LOCK = threading.Lock()


def _shared_breaker(base_url: str) -> ReachabilityBreaker:
    """The one breaker for ``base_url``, made on first use."""
    with _BREAKERS_LOCK:
        return _BREAKERS.setdefault(base_url.rstrip("/").lower(), ReachabilityBreaker())


_RESPONSE_FORMAT_WORDS = ("response_format", "json_schema", "json_object", "structured output")


def _rejects_response_format(exc: openai.BadRequestError) -> bool:
    """Whether a 400 is the endpoint refusing the requested JSON mode, the one case where the
    next, plainer JSON mode is worth trying. Any other 400 (bad model, prompt too long) is not."""
    message = str(exc).lower()
    return any(word in message for word in _RESPONSE_FORMAT_WORDS)


class OpenAICompatibleProvider:
    """``ChatProvider`` for any endpoint that speaks the OpenAI chat-completions protocol."""

    def __init__(
        self,
        name: str,
        settings: CloudProviderSettings,
        api_key: str,
        client: ClientLike | None = None,
        *,
        client_factory: Callable[[], ClientLike] | None = None,
        breaker: ReachabilityBreaker | None = None,
    ) -> None:
        self.name = name
        self.label = settings.label or name
        self._settings = settings
        self._key = api_key
        self._preset: ProviderPreset = preset_for(settings.preset)
        # An injected client cannot be rebuilt; a real one is, after a connection failure.
        self._client_factory = client_factory or (None if client else self._new_client)
        self._client: ClientLike = client or self._new_client()
        self._client_lock = threading.Lock()
        self._no_effort: set[str] = set()  # models that answered 400 to ``reasoning_effort``
        # Real clients share one breaker per host, so the chat and the embedder learn of an outage
        # together and a rebuilt context keeps it; a test's injected client gets its own.
        self._breaker = breaker or (
            ReachabilityBreaker() if client else _shared_breaker(settings.base_url)
        )
        # (input, output) USD per million tokens; seeded from settings, extended by discovery
        self._pricing: dict[str, tuple[float, float]] = dict(settings.pricing)
        for model_id, per_million in self._preset.embedding_prices.items():
            self._pricing.setdefault(model_id, (per_million, 0.0))  # the user's price wins

    # ------------------------------------------------------------------ helpers
    def _new_client(self) -> OpenAI:
        return OpenAI(
            base_url=self._settings.base_url,
            api_key=self._key,
            default_headers=self._preset.headers or None,
            timeout=openai.Timeout(
                connect=_CONNECT_TIMEOUT_SECONDS,
                read=_READ_TIMEOUT_SECONDS,
                write=_WRITE_TIMEOUT_SECONDS,
                pool=_POOL_TIMEOUT_SECONDS,
            ),
            max_retries=_MAX_RETRIES,
        )

    def _gate(self) -> None:
        """Fail at once while the provider is known to be down, so the fallback runs now."""
        wait = self._breaker.retry_in()
        if wait is not None:
            raise ProviderUnreachableError(
                f"{self.label} unreachable, retrying in {max(1, round(wait))}s"
            )

    def _connection_lost(self) -> None:
        """Remember the outage and drop pooled sockets, which may belong to a network that is
        gone (Wi-Fi change, VPN on/off); the next request opens fresh ones."""
        self._breaker.trip()
        if self._client_factory is None:
            return
        with self._client_lock:
            old, self._client = self._client, self._client_factory()
        try:
            old.close()
        except (OSError, RuntimeError):
            logger.debug("openai_compat: closing the old client failed", exc_info=True)

    def _translate(self, exc: Exception) -> ProviderError:
        text = scrub(str(exc), self._key)
        if isinstance(exc, openai.APIConnectionError | OSError):  # timeouts are included
            self._connection_lost()
        else:
            self._breaker.clear()  # an HTTP answer, even an error, proves the route works
        if isinstance(exc, openai.AuthenticationError):
            return ProviderError(f"{self.label}: the API key was rejected")
        if isinstance(exc, openai.NotFoundError):
            return ModelNotFoundError(f"{self.label}: {text}")
        if isinstance(
            exc, openai.RateLimitError | openai.APIConnectionError | openai.APITimeoutError
        ):
            return ProviderUnavailableError(f"{self.label} unavailable: {text}")
        return ProviderError(f"{self.label}: {text}")

    @staticmethod
    def _wire(messages: list[Message]) -> list[dict[str, str]]:
        return [{"role": m.role, "content": m.content} for m in messages]

    @staticmethod
    def _usage(raw: Any) -> Usage:  # noqa: ANN401
        if raw is None:
            return Usage()
        return Usage(int(raw.prompt_tokens or 0), int(raw.completion_tokens or 0))

    def _create(self, opts: ChatOptions, **request: Any) -> Any:  # noqa: ANN401
        """``chat.completions.create`` with the optional reasoning effort.

        Sent only when the preset declares support and the model has not refused it before. A 400
        that names the parameter (a model that does not reason) is answered by one retry without
        it, and the model is remembered so later requests skip the failed round trip.
        """
        model = str(request.get("model", ""))
        effort = opts.reasoning_effort
        if effort is None or not self._preset.reasoning_effort or model in self._no_effort:
            return self._create_capped(opts, **request)
        try:
            return self._create_capped(opts, reasoning_effort=effort, **request)
        except openai.BadRequestError as exc:
            if "reasoning" not in str(exc).lower():
                raise
            logger.info("openai_compat: %s does not take reasoning_effort; retrying without", model)
            self._no_effort.add(model)
            return self._create_capped(opts, **request)

    def _create_capped(self, opts: ChatOptions, **request: Any) -> Any:  # noqa: ANN401
        """``chat.completions.create`` with the reply-length cap in the spelling the API wants.

        Most endpoints take ``max_tokens``; OpenAI's newer models insist on
        ``max_completion_tokens`` and answer 400 to the old name, so that is tried next.
        """
        if opts.max_tokens is None:
            return self._client.chat.completions.create(**request)
        try:
            return self._client.chat.completions.create(max_tokens=opts.max_tokens, **request)
        except openai.BadRequestError as exc:
            if "max_tokens" not in str(exc) and "max_completion_tokens" not in str(exc):
                raise
            return self._client.chat.completions.create(
                max_completion_tokens=opts.max_tokens, **request
            )

    # ------------------------------------------------------------------ chat
    def stream_chat(
        self, messages: list[Message], model: str, options: ChatOptions | None = None
    ) -> Iterator[ChatChunk]:
        opts = options or ChatOptions()
        self._gate()
        answered = False
        stream: Any = None
        try:
            stream = self._create(
                opts,
                model=model,
                messages=self._wire(messages),
                temperature=opts.temperature,
                stream=True,
                stream_options={"include_usage": True},
            )
            usage = Usage()
            for event in stream:
                self._breaker.clear()
                if event.usage is not None:
                    usage = self._usage(event.usage)
                if event.choices:
                    text = event.choices[0].delta.content
                    if text:
                        answered = True
                        yield ChatChunk(text)
            yield ChatChunk("", usage)
        except (openai.OpenAIError, OSError) as exc:
            error = self._translate(exc)
            if answered and isinstance(error, ProviderUnavailableError):
                raise ProviderUnavailableError(f"{self.label}: {_LOST_MID_ANSWER}") from exc
            raise error from exc
        finally:
            close = getattr(stream, "close", None)  # frees the socket if the reader stops early
            if close is not None:
                close()
        if not answered:
            # Reasoning models stream their thinking outside ``content``; if it uses the whole
            # reply cap, nothing is left to show. Say so instead of answering with a blank.
            raise ProviderError(
                f"{self.label}: {model} returned no text (it may have spent the reply limit on "
                "reasoning); raise the reply limit or pick another model"
            )

    def chat_json(
        self,
        messages: list[Message],
        model: str,
        schema: dict[str, Any],
        options: ChatOptions | None = None,
    ) -> JsonResult:
        opts = options or ChatOptions()
        formats: list[dict[str, Any] | None] = [
            {"type": "json_schema", "json_schema": {"name": "result", "schema": schema}},
            {"type": "json_object"},
        ]
        if self._preset.json_mode == "prompt":
            formats = [None]  # the service ignores response_format: the prompt carries the schema
        self._gate()
        wire = self._wire(messages)
        last: Exception | None = None
        for index, response_format in enumerate(formats):
            payload = wire
            if index == 1 or response_format is None:  # needs the schema spelled out in the prompt
                payload = [
                    *wire,
                    {"role": "user", "content": "Reply with JSON matching: " + json.dumps(schema)},
                ]
            extra = {} if response_format is None else {"response_format": response_format}
            try:
                response = self._create(
                    opts,
                    model=model,
                    messages=payload,
                    temperature=opts.temperature,
                    timeout=_JSON_TIMEOUT,
                    **extra,
                )
            except openai.BadRequestError as exc:
                if not _rejects_response_format(exc):  # a real error, not a missing JSON mode
                    raise self._translate(exc) from exc
                last = exc
                continue
            except (openai.OpenAIError, OSError) as exc:
                raise self._translate(exc) from exc
            try:
                data = json.loads(response.choices[0].message.content)
            except (TypeError, json.JSONDecodeError) as exc:
                raise InvalidJsonError(f"{self.label}: model returned invalid JSON: {exc}") from exc
            self._breaker.clear()
            return JsonResult(data, self._usage(response.usage))
        raise self._translate(last or RuntimeError("no JSON mode accepted"))

    # ------------------------------------------------------------------ discovery and cost
    def list_models(self) -> list[ModelInfo]:
        self._gate()
        try:
            listing = self._client.models.list()
        except (openai.OpenAIError, OSError) as exc:
            raise self._translate(exc) from exc
        self._breaker.clear()
        models: list[ModelInfo] = []
        for entry in listing.data:
            model_id = self._clean_id(entry.id)
            if self._preset.exclude and self._preset.exclude.search(model_id):
                continue
            self._remember_pricing(entry, model_id)
            models.append(
                ModelInfo(
                    name=model_id,
                    provider=self.name,
                    context_length=getattr(entry, "context_length", None),
                    capabilities=frozenset({CAP_COMPLETION}),
                )
            )
        return sorted(models, key=lambda info: info.name.lower())

    def list_embedding_models(self) -> list[ModelInfo]:
        """The models that can embed text: the listing's embedding ids plus the preset's known
        ones (some services keep embeddings out of ``/models``). Empty for a service with no
        ``/embeddings`` endpoint. The chat listing (``list_models``) is unchanged."""
        if not self._preset.embeddings:
            return []
        self._gate()
        try:
            listing = self._client.models.list()
        except (openai.OpenAIError, OSError) as exc:
            raise self._translate(exc) from exc
        self._breaker.clear()
        names = {self._clean_id(entry.id) for entry in listing.data}
        found = {name for name in names if EMBEDDING_MODEL_ID.search(name)}
        found |= set(self._preset.embedding_prices)
        return [
            ModelInfo(name=name, provider=self.name, capabilities=frozenset({CAP_EMBEDDING}))
            for name in sorted(found, key=str.lower)
        ]

    def embed(self, model: str, texts: list[str]) -> EmbeddingBatch:
        """One ``/embeddings`` request. Errors are translated and the key scrubbed from them."""
        self._gate()
        try:
            response = self._client.embeddings.create(model=model, input=texts)
        except (openai.OpenAIError, OSError) as exc:
            raise self._translate(exc) from exc
        self._breaker.clear()
        ordered = sorted(response.data, key=lambda item: item.index)
        usage = getattr(response, "usage", None)
        return EmbeddingBatch(
            [list(item.embedding) for item in ordered], int(getattr(usage, "prompt_tokens", 0) or 0)
        )

    def _clean_id(self, raw_id: str) -> str:
        prefix = self._preset.strip_prefix
        return raw_id.removeprefix(prefix) if prefix else raw_id

    def _remember_pricing(self, entry: Any, model_id: str) -> None:  # noqa: ANN401
        """OpenRouter's catalogue lists USD per token; convert to per million."""
        pricing = getattr(entry, "pricing", None)
        if not isinstance(pricing, dict):
            return
        try:
            self._pricing.setdefault(
                model_id,
                (
                    float(pricing["prompt"]) * _PER_MILLION,
                    float(pricing["completion"]) * _PER_MILLION,
                ),
            )
        except (KeyError, TypeError, ValueError):
            logger.debug("openai_compat: unusable pricing for %s", model_id)

    def capabilities(self, model: str) -> frozenset[str]:
        return frozenset({CAP_COMPLETION})

    def estimate_cost(self, model: str, usage: Usage) -> float:
        """USD for ``usage`` at the model's price; 0 when the price is unknown."""
        price = self._pricing.get(model)
        if price is None:
            return 0.0
        return (usage.prompt_tokens * price[0] + usage.completion_tokens * price[1]) / _PER_MILLION

    def has_price(self, model: str) -> bool:
        return model in self._pricing

    def price(self, model: str) -> tuple[float, float] | None:
        """(input, output) USD per million tokens, or None when neither the user nor the
        provider's listing gave one."""
        return self._pricing.get(model)
