"""Second-stage ranking: a model re-reads the top hybrid candidates against the query.

The fused vector + BM25 score is cheap but coarse. A reranker judges each candidate chunk with
the query beside it, which separates "mentions the words" from "answers the question". Its
verdict (0..1) is blended with the fused score, so a weak reranker cannot throw away what
retrieval already knew. Everything here is pure; the model call sits behind ``Reranker``.
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Protocol

from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.search.retrieval import Candidate
from localdoc_finder.application.settings import SearchSettings
from localdoc_finder.application.skills.base import SkillContext

logger = logging.getLogger(__name__)

RERANKER_KEY = "reranker"  # SkillContext.extras key
LOGPROB_FLOOR = -20.0  # stands in for a verdict token the model did not rank at all


class Reranker(Protocol):
    """Scores how well each text answers the query."""

    def score(self, query: str, texts: Sequence[str], *, cpu: bool = False) -> list[float]:
        """One value in 0..1 per text, in order. Raises ``ProviderError`` when it cannot judge."""
        ...


def yes_no_score(top_logprobs: Sequence[tuple[str, float]]) -> float:
    """Probability of "yes" against "no" from a first token's top log-probabilities.

    Tokens match ignoring case and surrounding spaces. A verdict the model left out counts as
    ``LOGPROB_FLOOR``; neither present gives 0.5 (no opinion).
    """
    best = {"yes": LOGPROB_FLOOR, "no": LOGPROB_FLOOR}
    seen = False
    for token, logprob in top_logprobs:
        word = token.strip().lower()
        if word in best:
            best[word] = max(best[word], logprob)
            seen = True
    if not seen:
        return 0.5
    return _sigmoid(best["yes"] - best["no"])


def _sigmoid(x: float) -> float:
    """1 / (1 + e^-x) without overflow for large negative ``x``."""
    z = math.exp(-abs(x))
    return 1.0 / (1.0 + z) if x >= 0 else z / (1.0 + z)


def rerank(candidates: list[Candidate], scores: Sequence[float], blend: float) -> list[Candidate]:
    """``candidates`` with the head re-sorted by ``(1 - blend) x fused + blend x rerank score``.

    ``scores`` belong to the first ``len(scores)`` candidates; the rest keep their order after
    them. The fused score is taken relative to the head's best so both parts live on 0..1, then
    the blend is scaled back by that best, so scores stay comparable with the unreranked ones
    (file ranking adds name and project terms on the fused scale).
    """
    head, tail = candidates[: len(scores)], candidates[len(scores) :]
    if not head:
        return list(candidates)
    best = max(c.score for c in head)
    top = best if best > 0 else 1.0  # all-zero fused scores: the verdicts alone decide
    ranked = [
        replace(c, score=top * ((1 - blend) * (c.score / top) + blend * s))
        for c, s in zip(head, scores, strict=True)
    ]
    ranked.sort(key=lambda c: c.score, reverse=True)
    return [*ranked, *tail]


def rerank_candidates(
    reranker: Reranker | None,
    cfg: SearchSettings,
    query: str,
    candidates: list[Candidate],
    *,
    cpu: bool = False,
) -> list[Candidate]:
    """Reorder the top ``rerank_top_n`` candidates; any failure keeps the original order."""
    if reranker is None or not cfg.rerank:
        return candidates
    return rerank_with(reranker, cfg, query, candidates, cpu=cpu)


def rerank_with(
    reranker: Reranker,
    cfg: SearchSettings,
    query: str,
    candidates: list[Candidate],
    *,
    cpu: bool = False,
) -> list[Candidate]:
    """``rerank_candidates`` without the ``cfg.rerank`` switch (the caller already decided)."""
    if len(candidates) < 2:
        return candidates
    head = candidates[: cfg.rerank_top_n]
    try:
        scores = reranker.score(query, [str(c.row["text"]) for c in head], cpu=cpu)
    except ProviderError as exc:
        logger.warning("rerank: skipped, keeping the retrieval order: %s", exc)
        return candidates
    if len(scores) != len(head):
        logger.warning("rerank: %s scores for %s texts, keeping the order", len(scores), len(head))
        return candidates
    return rerank(candidates, scores, cfg.rerank_blend)


def rerank_for(ctx: SkillContext, query: str, candidates: list[Candidate]) -> list[Candidate]:
    """``candidates`` reordered by the context reranker, if it has one (``rerank_candidates``).

    The reranker runs on the CPU while a chat session or the battery owns the GPU, and always
    frees its model before returning, so the chat model is never loaded beside it.
    """
    found = ctx.extras.get(RERANKER_KEY)
    reranker: Reranker | None = found if hasattr(found, "score") else None
    return rerank_candidates(
        reranker, ctx.settings.search, query, candidates, cpu=ctx.query_on_cpu()
    )
