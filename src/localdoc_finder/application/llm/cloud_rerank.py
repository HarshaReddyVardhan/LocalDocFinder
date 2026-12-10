"""Reranking with the cloud chat model, for answers that are going to the cloud anyway.

Ask and Chat retrieve passages by fused vector + keyword score, which still ranks a file that
merely mentions the words above one that answers the question. When the answer itself will be
written by the cloud model, that model first reads the top passages and rates each from 0 to 10,
in ONE request. The ratings feed the same blend as the local reranker (``core.rerank``).

Privacy rules, all inherited rather than re-implemented:
* the request goes through the guarded ``CloudChatProvider``, so consent, the budget, ID masking
  and spend tracking apply exactly as for an answer;
* passages of files under the never-send rules are never put in the request;
* without the user's consent nothing is sent and nobody is prompted. A GUI request that still
  waits for the user's yes plans the rerank instead (``RerankPlan``): the consent preview shows
  exactly the passages the plan will send, and the rerank runs once the user has agreed;
* the passages are untrusted file text: fenced, and the model is told to treat them as data.
"""

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, Field, ValidationError

from localdoc_finder.application.llm.cloud import CloudContext, CloudRouter
from localdoc_finder.application.llm.gateway import (
    ChatBlockedError,
    ConsentRequiredError,
    LlmGateway,
)
from localdoc_finder.application.ports.providers import InvalidJsonError, Message, ProviderError
from localdoc_finder.application.search.rerank import rerank_with
from localdoc_finder.application.search.retrieval import Candidate
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.application.skills.never_send import is_never_send, without_never_send
from localdoc_finder.domain.models.catalog import ROLE_RERANKER
from localdoc_finder.domain.prompts.prompt_safety import fence_for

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


@dataclass(frozen=True)
class RerankPlan:
    """A cloud rerank that waits for the user's consent, with its passages fixed up front.

    ``passages`` are the top ``rerank_top_n`` sendable candidates in retrieval order. They are a
    superset of what the answer may use, and the consent preview shows all of them, so what the
    user approves is what leaves: the rerank sends exactly these, the answer a subset.
    """

    query: str
    passages: list[Candidate]

    def preview_line(self) -> str:
        """The one line the consent preview shows beside the passages."""
        return (
            f"The cloud model first ranks these {len(self.passages)} passages, "
            "then answers from the best of them."
        )


@dataclass(frozen=True)
class RerankOutcome:
    """The candidates after the cloud rerank, and how many passages were sent to be rated."""

    candidates: list[Candidate]
    ranked: int = 0  # 0: nothing was sent (no consent, budget spent, too few passages)


def ranking_note(ranked: int, used: int) -> str:
    """``12 passages ranked, 5 used`` for the note after an answer, or ``""`` without a rerank."""
    if not ranked:
        return ""
    noun = "passage" if ranked == 1 else "passages"
    return f"{ranked} {noun} ranked, {used} used"


def _is_private(ctx: SkillContext, candidate: Candidate) -> bool:
    return is_never_send(ctx, str(candidate.row["path"]))


def plan_cloud_rerank(
    ctx: SkillContext, query: str, candidates: list[Candidate]
) -> RerankPlan | None:
    """The rerank to run after the user's consent, or ``None`` when it is not waiting for one.

    ``None`` also when the cloud rerank is off or there is nothing to reorder; the caller then
    uses ``cloud_rerank_outcome`` (consent already given: session consent or ``--cloud-ok``).
    """
    cloud = ctx.extras.get("cloud")
    if not isinstance(cloud, CloudContext) or cloud.consent.granted:
        return None
    if cloud_reranker_for(ctx) is None:
        return None
    sendable = [c for c in candidates if not _is_private(ctx, c)]
    passages = sendable[: ctx.settings.search.rerank_top_n]
    return RerankPlan(query, passages) if len(passages) >= 2 else None


def run_cloud_rerank(ctx: SkillContext, plan: RerankPlan) -> RerankOutcome:
    """Run a planned rerank (the user has agreed by now): the plan's passages, reordered.

    A failure keeps the retrieval order, as for any cloud rerank.
    """
    return cloud_rerank_outcome(ctx, plan.query, list(plan.passages))


def cloud_rerank_outcome(
    ctx: SkillContext, query: str, candidates: list[Candidate]
) -> RerankOutcome:
    """``candidates`` reordered by the cloud model, for a request that will be answered there.

    The caller has already decided the answer goes to the cloud (``LlmGateway.will_use_cloud``);
    this never runs for Search. Any failure, a missing consent included, keeps the order.
    """
    reranker = cloud_reranker_for(ctx)
    if reranker is None or len(candidates) < 2:
        return RerankOutcome(candidates)
    # never-send files stay where they are and are not shown to the model
    held_back = {i for i, c in enumerate(candidates) if _is_private(ctx, c)}
    sendable = [c for i, c in enumerate(candidates) if i not in held_back]
    if len(sendable) < 2:
        return RerankOutcome(candidates)
    try:
        ranked = rerank_with(reranker, ctx.settings.search, query, sendable)
    except ConsentRequiredError:
        logger.debug("cloud rerank: no cloud consent yet, keeping the retrieval order")
        return RerankOutcome(candidates)
    except ChatBlockedError as exc:
        logger.info("cloud rerank: skipped, keeping the retrieval order: %s", exc)
        return RerankOutcome(candidates)
    for i in sorted(held_back):  # ascending, so each lands at its original position
        ranked.insert(i, candidates[i])
    return RerankOutcome(ranked, min(len(sendable), ctx.settings.search.rerank_top_n))


def cloud_rerank_for(ctx: SkillContext, query: str, candidates: list[Candidate]) -> list[Candidate]:
    """``cloud_rerank_outcome`` without the count."""
    return cloud_rerank_outcome(ctx, query, candidates).candidates


@dataclass(frozen=True)
class CloudCandidates:
    """Candidates readied for a cloud request: what may be sent, and what the rerank decided."""

    candidates: list[Candidate]  # never-send files removed, reordered when a rerank ran
    withheld: int = 0  # distinct never-send files kept out
    plan: RerankPlan | None = None  # a rerank still waiting for the user's yes
    ranked: int = 0  # passages the cloud model rated (0: none were sent)


def prepare_for_cloud(
    ctx: SkillContext, query: str, candidates: list[Candidate], *, rerank: bool = True
) -> CloudCandidates:
    """Drop never-send files, then plan or run the cloud rerank, in that order.

    ``rerank=False`` is for a request that goes out through another route (an outbound-only
    check): the privacy filter applies, the rerank does not. With a plan, ``candidates`` keeps the
    retrieval order: the consent preview and the later rerank use ``plan.passages``.
    """
    kept, withheld = without_never_send(ctx, candidates)
    if not rerank:
        return CloudCandidates(kept, withheld)
    plan = plan_cloud_rerank(ctx, query, kept)
    if plan is not None:  # waits for the user's yes: the preview shows every passage
        return CloudCandidates(kept, withheld, plan)
    outcome = cloud_rerank_outcome(ctx, query, kept)
    return CloudCandidates(outcome.candidates, withheld, ranked=outcome.ranked)
