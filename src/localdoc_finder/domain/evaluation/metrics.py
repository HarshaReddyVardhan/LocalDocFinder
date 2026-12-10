"""Pure ranking metrics for ``ldf eval``: rank, recall, MRR, nDCG, precision and false positives.

A result is relevant when any ``expect`` substring appears in its path (case-insensitive, ``/``
and ``\\`` are equivalent).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from localdoc_finder.domain.evaluation.query import EvalQuery

K = 10  # recall@K and nDCG@K
TOP = 5  # P@TOP, and the window a negative must stay out of
PERCENTILES = (10, 25, 50, 75, 90)


@dataclass
class LegScore:
    """Quality of one retrieval path. Recall, MRR, nDCG and P@5 are averaged over the queries
    with ``expect``; the false-positive rate over the queries with a negative constraint.
    ``strong_recall`` counts only the strong results: a relevant file shown as "less relevant"
    is found, but not vouched for."""

    recall: float = 0.0
    strong_recall: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0
    p_at_5: float = 0.0
    fp_rate: float = 0.0
    missed: list[str] = field(default_factory=list)
    false_positives: list[str] = field(default_factory=list)


def norm(path: str) -> str:
    return path.replace("\\", "/").lower()


def matches(path: str, patterns: Sequence[str]) -> bool:
    normed = norm(path)
    return any(norm(p) in normed for p in patterns)


def rank_of(paths: Sequence[str], expect: Sequence[str]) -> int:
    """1-based rank of the first result matching any expected substring, else 0."""
    for rank, path in enumerate(paths[:K], 1):
        if matches(path, expect):
            return rank
    return 0


def ndcg_at(paths: Sequence[str], expect: Sequence[str], k: int = K) -> float:
    """Binary nDCG@k with one ideal hit per expected pattern.

    A pattern counts once, at the first result it matches, so a pattern matching two files
    cannot push the score above 1.
    """
    if not expect:
        return 0.0
    unmatched = [norm(e) for e in expect]
    dcg = 0.0
    for rank, path in enumerate(paths[:k], 1):
        normed = norm(path)
        hit = next((p for p in unmatched if p in normed), None)
        if hit is not None:
            unmatched.remove(hit)
            dcg += 1 / np.log2(rank + 1)
    ideal = sum(1 / np.log2(rank + 1) for rank in range(1, min(len(expect), k) + 1))
    return float(dcg / ideal)


def precision_at(paths: Sequence[str], expect: Sequence[str], k: int = TOP) -> float:
    """Share of the top ``k`` slots holding a relevant file."""
    return sum(matches(p, expect) for p in paths[:k]) / k


def is_false_positive(strong: Sequence[str], query: EvalQuery, k: int = TOP) -> bool:
    """A query the corpus cannot answer got a strong result, or a forbidden path reached the top
    of the strong results. Weak results ("less relevant") are shown but vouch for nothing."""
    top = strong[:k]
    if query.expect_none and top:
        return True
    return any(matches(p, query.not_expected) for p in top)


@dataclass(frozen=True)
class EvalRun:
    """One query's results: all of them in order, and the strong ones."""

    query: EvalQuery
    paths: Sequence[str]
    strong: Sequence[str]


def score_leg(runs: Sequence[EvalRun]) -> LegScore:
    """Aggregate per-query results: ranking metrics over everything returned, false positives
    over the strong results only."""
    score = LegScore()
    positives = [run for run in runs if run.query.positive]
    for run in positives:
        query, paths = run.query, run.paths
        rank = rank_of(paths, query.expect)
        if rank:
            score.recall += 1
            score.mrr += 1 / rank
        else:
            score.missed.append(query.text)
        score.strong_recall += bool(rank_of(run.strong, query.expect))
        score.ndcg += ndcg_at(paths, query.expect)
        score.p_at_5 += precision_at(paths, query.expect)
    if positives:
        for name in ("recall", "strong_recall", "mrr", "ndcg", "p_at_5"):
            setattr(score, name, getattr(score, name) / len(positives))
    judged = [run for run in runs if run.query.negative]
    for run in judged:
        if is_false_positive(run.strong, run.query):
            score.false_positives.append(run.query.text)
    score.fp_rate = len(score.false_positives) / len(judged) if judged else 0.0
    return score


def percentiles(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    return [float(v) for v in np.percentile(np.asarray(values), PERCENTILES)]
