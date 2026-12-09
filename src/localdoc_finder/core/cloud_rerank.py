"""Reranking with the cloud chat model, for answers that are going to the cloud anyway.

Ask and Chat retrieve passages by fused vector + keyword score, which still ranks a file that
merely mentions the words above one that answers the question. When the answer itself will be
written by the cloud model, that model first reads the top passages and rates each from 0 to 10,
in ONE request. The ratings feed the same blend as the local reranker (``core.rerank``).

Privacy rules, all inherited rather than re-implemented:
* the request goes through the guarded ``CloudChatProvider``, so consent, the budget, ID masking
  and spend tracking apply exactly as for an answer;
* passages of files under the never-send rules are never put in the request;
* without the user's consent nothing is sent and nobody is prompted: the retrieval order stays,
  and the answer request itself asks as usual;
* the passages are untrusted file text: fenced, and the model is told to treat them as data.
"""

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Annotated, Any

from pydantic import BaseModel, Field, ValidationError

from localdoc_finder.core.cloud import CloudRouter
from localdoc_finder.core.llm import ChatBlockedError, ConsentRequiredError, LlmGateway
from localdoc_finder.core.models.catalog import ROLE_RERANKER
from localdoc_finder.core.privacy.policy import PrivacyFilter
from localdoc_finder.core.prompt_safety import fence_for
from localdoc_finder.core.providers.base import InvalidJsonError, Message, ProviderError
from localdoc_finder.core.rerank import rerank_with
from localdoc_finder.core.retrieval import Candidate
from localdoc_finder.core.skills.base import SkillContext

logger = logging.getLogger(__name__)

# Every passage is billed as input, and a long chunk rarely needs more than its opening to be
# judged relevant; the cap keeps one request small however many passages and however big a chunk.
PASSAGE_MAX_CHARS = 1200
MAX_RATING = 10  # the scale the model is asked to use
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"scores": {"type": "array", "items": {"type": "integer"}}},
    "required": ["scores"],
}

_SYSTEM = (
    "You rate how well passages from the user's files help answer a question. Rate each "
    f"passage from 0 (unrelated, or only mentions some of the same words) to {MAX_RATING} "
    "(directly answers the question). Judge meaning, not word overlap. Reply with JSON only: "
    '{{"scores": [one integer per passage, in the order given]}}.\n\n{rule}'
)


class _Verdict(BaseModel):
    """The model's reply. Any finite number is accepted (7.0, "7"); the range is clamped later."""

    scores: list[Annotated[float, Field(allow_inf_nan=False)]]


def passage_messages(query: str, texts: Sequence[str]) -> list[Message]:
    """The one request: the question and every passage, numbered and fenced."""
    clipped = [text[:PASSAGE_MAX_CHARS] for text in texts]
    fence = fence_for(*clipped)
    blocks = "\n\n".join(f"[{n}]\n{fence.wrap(text)}" for n, text in enumerate(clipped, 1))
    user = f"Question: {query}\n\nPassages:\n\n{blocks}\n\nRate all {len(clipped)} passages."
    return [Message("system", _SYSTEM.format(rule=fence.rule)), Message("user", user)]


def parse_scores(data: object, expected: int) -> list[float]:
    """Ratings as 0..1, one per passage. Anything else is untrusted output: ``ProviderError``."""
    try:
        verdict = _Verdict.model_validate(data)
    except ValidationError as exc:
        raise InvalidJsonError("the rerank reply was not a list of scores") from exc
    if len(verdict.scores) != expected:
        raise InvalidJsonError(f"{len(verdict.scores)} rerank scores for {expected} passages")
    return [min(max(score, 0.0), MAX_RATING) / MAX_RATING for score in verdict.scores]


class CloudReranker:
    """A ``Reranker`` that asks the cloud chat model, once per call."""

    def __init__(self, gateway: LlmGateway, router: CloudRouter, *, timeout_seconds: float) -> None:
        self._gateway = gateway
        self._router = router
        self._timeout = timeout_seconds

    def score(self, query: str, texts: Sequence[str], *, cpu: bool = False) -> list[float]:
        """Ratings in 0..1 (``cpu`` is irrelevant here). Raises ``ProviderError`` when the model
        is unavailable, too slow or answers with something unusable; a missing consent or a spent
        budget raises ``ChatBlockedError`` untouched, for the caller to treat as "no rerank"."""
        if not texts:
            return []
        # The reranker role's own cloud model if the user set one, else the chat model.
        target = self._router.cloud_target(ROLE_RERANKER)
        if target is None:
            raise ProviderError("no cloud model is configured for reranking")
        messages = passage_messages(query, texts)
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(
                self._gateway.chat_json, messages, RESPONSE_SCHEMA, ROLE_RERANKER, target=target
            )
            try:
                result = future.result(timeout=self._timeout)
            except FutureTimeout as exc:
                raise ProviderError(
                    f"the cloud rerank took longer than {self._timeout:g} s"
                ) from exc
        finally:
            pool.shutdown(wait=False)  # a slow call finishes (and is billed) in the background
        return parse_scores(result.data, len(texts))


def cloud_reranker_for(ctx: SkillContext) -> CloudReranker | None:
    """The cloud reranker for this context, or ``None`` when the feature is off or no cloud
    provider is set up."""
    cfg = ctx.settings.search
    gateway = ctx.extras.get("llm")
    if not cfg.cloud_rerank or not isinstance(gateway, LlmGateway):
        return None
    if not isinstance(gateway.router, CloudRouter):
        return None
    return CloudReranker(gateway, gateway.router, timeout_seconds=cfg.rerank_timeout_seconds)


def cloud_rerank_for(ctx: SkillContext, query: str, candidates: list[Candidate]) -> list[Candidate]:
    """``candidates`` reordered by the cloud model, for a request that will be answered there.

    The caller has already decided the answer goes to the cloud (``LlmGateway.will_use_cloud``);
    this never runs for Search. Any failure, a missing consent included, keeps the order.
    """
    reranker = cloud_reranker_for(ctx)
    if reranker is None or len(candidates) < 2:
        return candidates
    privacy = ctx.extras.get("privacy")
    held_back = {  # never-send files stay where they are and are not shown to the model
        i
        for i, c in enumerate(candidates)
        if isinstance(privacy, PrivacyFilter) and privacy.is_never_send(str(c.row["path"]))
    }
    sendable = [c for i, c in enumerate(candidates) if i not in held_back]
    try:
        ranked = rerank_with(reranker, ctx.settings.search, query, sendable)
    except ConsentRequiredError:
        logger.debug("cloud rerank: no cloud consent yet, keeping the retrieval order")
        return candidates
    except ChatBlockedError as exc:
        logger.info("cloud rerank: skipped, keeping the retrieval order: %s", exc)
        return candidates
    for i in sorted(held_back):  # ascending, so each lands at its original position
        ranked.insert(i, candidates[i])
    return ranked
