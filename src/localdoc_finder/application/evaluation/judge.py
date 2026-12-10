"""Answer scoring for ``ldf eval --ask``: per-query answer metrics and the LLM-judge prompt."""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from localdoc_finder.application.llm.rag import Source, format_sources
from localdoc_finder.application.ports.providers import Message
from localdoc_finder.domain.evaluation.metrics import matches
from localdoc_finder.domain.evaluation.query import EvalQuery
from localdoc_finder.domain.prompts.prompt_safety import fence_for


@dataclass
class AnswerScore:
    """Quality of the generated answers (``--ask``). A metric is ``None`` when no query could
    measure it (no ``answer_has``, no ``expect_none``, no judge), so "n/a" is not read as 0."""

    queries: int = 0
    source_recall: float | None = None  # expected file among the sources packed into the prompt
    fact_hit_rate: float | None = None  # share of ``answer_has`` facts found in the answer
    citation_validity: float | None = None  # answers citing at least one source, all real
    not_found_accuracy: float | None = None  # unanswerable questions correctly refused
    false_refusal_rate: float | None = None  # answerable questions wrongly refused
    faithfulness: float | None = None  # judge: share of claims the sources support
    p50_seconds: float = 0.0
    p90_seconds: float = 0.0
    no_source: list[str] = field(default_factory=list)
    missed_facts: list[str] = field(default_factory=list)
    bad_citations: list[str] = field(default_factory=list)
    answered_anyway: list[str] = field(default_factory=list)
    wrongly_refused: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------- answer metrics
@dataclass(frozen=True)
class AnswerRun:
    """One query's generated answer and what went into it."""

    query: EvalQuery
    source_paths: Sequence[str]  # files packed into the prompt
    answer: str
    not_found: bool
    cited: int  # distinct real sources the answer cites
    invalid: int  # distinct cited numbers that match no source
    seconds: float
    faithfulness: float | None = None


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def facts_found(answer: str, facts: Sequence[str]) -> int:
    """How many of ``facts`` the answer contains (case and whitespace do not matter)."""
    squashed = _squash(answer)
    return sum(_squash(fact) in squashed for fact in facts)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def score_answers(runs: Sequence[AnswerRun]) -> AnswerScore:
    """Aggregate per-query answers. Nothing here calls a model."""
    score = AnswerScore(queries=len(runs))
    positives = [r for r in runs if r.query.positive]
    sourced = [1.0 if any(matches(p, r.query.expect) for p in r.source_paths) else 0.0
               for r in positives]  # fmt: skip
    for run, found in zip(positives, sourced, strict=True):
        if not found:
            score.no_source.append(run.query.text)
    score.source_recall = _mean(sourced)

    factual = [r for r in runs if r.query.answer_has]
    hits = []
    for run in factual:
        found = facts_found(run.answer, run.query.answer_has)
        hits.append(found / len(run.query.answer_has))
        if found < len(run.query.answer_has):
            score.missed_facts.append(run.query.text)
    score.fact_hit_rate = _mean(hits)

    answered = [r for r in runs if not r.not_found]
    valid = []
    for run in answered:
        ok = run.cited > 0 and run.invalid == 0
        valid.append(1.0 if ok else 0.0)
        if not ok:
            score.bad_citations.append(run.query.text)
    score.citation_validity = _mean(valid)

    unanswerable = [r for r in runs if r.query.expect_none]
    score.answered_anyway = [r.query.text for r in unanswerable if not r.not_found]
    score.not_found_accuracy = _mean([1.0 if r.not_found else 0.0 for r in unanswerable])
    score.wrongly_refused = [r.query.text for r in positives if r.not_found]
    score.false_refusal_rate = _mean([1.0 if r.not_found else 0.0 for r in positives])
    score.faithfulness = _mean([r.faithfulness for r in runs if r.faithfulness is not None])
    if runs:
        seconds = [r.seconds for r in runs]
        score.p50_seconds = statistics.median(seconds)
        score.p90_seconds = float(np.percentile(np.asarray(seconds), 90))
    return score


_JUDGE_PROMPT = (
    "You check an ANSWER against numbered SOURCES. Count the factual claims the answer makes, "
    "ignoring citation markers like [1], and how many of them the sources support. A claim the "
    "sources do not state, or contradict, is unsupported. Reply as JSON."
)
JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "total_claims": {"type": "integer", "minimum": 0},
        "supported_claims": {"type": "integer", "minimum": 0},
    },
    "required": ["total_claims", "supported_claims"],
}


def judge_messages(question: str, answer: str, sources: Sequence[Source]) -> list[Message]:
    fence = fence_for(answer, *(source.text for source in sources))
    body = (
        f"Sources:\n\n{format_sources(sources, fence)}\n\nQuestion: {question}\n\n"
        f"Answer:\n{fence.wrap(answer)}"
    )
    return [Message("system", f"{_JUDGE_PROMPT}\n\n{fence.rule}"), Message("user", body)]


def faithfulness_of(verdict: object) -> float | None:
    """Supported share of the claims in a judge verdict; ``None`` when it is unusable or the
    answer made no claims. The judge is a model: its output is validated, not trusted."""
    if not isinstance(verdict, dict):
        return None
    total, supported = verdict.get("total_claims"), verdict.get("supported_claims")
    if not isinstance(total, int) or not isinstance(supported, int) or total <= 0 or supported < 0:
        return None
    return min(supported, total) / total
