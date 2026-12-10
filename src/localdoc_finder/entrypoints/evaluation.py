"""Evaluation harness: compare embedding models on YOUR queries, for recall and for precision.

Each model gets its own throw-away index under ``<data dir>/eval/`` so the real index is never
touched. A result is relevant when any ``expect`` substring appears in its path (case-insensitive,
``/`` and ``\\`` are equivalent); results are collapsed to one entry per file.

Precision needs queries that should *not* match: ``expect_none: true`` marks a question the
corpus cannot answer, and ``not: [...]`` lists paths that must stay out of the top 5. Every query
runs twice, through the full search pipeline and through the vector leg alone, so the embedder's
quality is not mixed up with keyword and filename effects. ``--calibrate`` reports the cosine
similarities of true hits against negatives, the input for a per-model similarity floor.

``--ask`` also runs every query through the Ask skill and scores the *answers*: was the expected
file among the packed sources, did the answer contain the facts listed in ``answer_has``, are its
citations real, did unanswerable questions get "Not found", and how long it took. ``--judge``
adds a faithfulness score from the local chat model.
"""

import logging
import re
import shutil
import statistics
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from localdoc_finder.application.doctypes.base import DocTypeClassifierSet
from localdoc_finder.application.extraction.base import (
    ExtractContext,
    ExtractorSet,
    NullOcr,
    OcrEngine,
)
from localdoc_finder.application.indexing.indexer import Indexer
from localdoc_finder.application.llm.gateway import ChatBlockedError, LlmGateway, NoChatModelError
from localdoc_finder.application.llm.rag import Source, format_sources
from localdoc_finder.application.ports.providers import EmbedKind, Message, ProviderError
from localdoc_finder.application.ports.store import CHUNKS, QueueItem, StateStore, VectorStore
from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.projects import Projects
from localdoc_finder.application.scope import ScopePolicy
from localdoc_finder.application.search.rerank import RERANKER_KEY, Reranker
from localdoc_finder.application.settings import PowerSettings, SearchSettings, Settings
from localdoc_finder.application.skills.ask import AskSkill
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.application.skills.search import SearchSkill
from localdoc_finder.domain.errors import LdfError
from localdoc_finder.domain.models.catalog import ROLE_CHAT
from localdoc_finder.domain.prompts.prompt_safety import fence_for
from localdoc_finder.infrastructure.store.lance import LanceStore
from localdoc_finder.infrastructure.store.sqlite import StateDb

logger = logging.getLogger(__name__)

K = 10  # recall@K and nDCG@K
TOP = 5  # P@TOP, and the window a negative must stay out of
PERCENTILES = (10, 25, 50, 75, 90)
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class EvaluationError(LdfError, ValueError):
    """The evaluation spec is invalid."""


@dataclass(frozen=True)
class EvalQuery:
    text: str
    expect: tuple[str, ...] = ()
    not_expected: tuple[str, ...] = ()
    expect_none: bool = False  # nothing in the corpus answers it
    answer_has: tuple[str, ...] = ()  # facts a correct answer contains (``--ask`` only)

    @property
    def positive(self) -> bool:
        return bool(self.expect)

    @property
    def negative(self) -> bool:
        return self.expect_none or bool(self.not_expected)


@dataclass(frozen=True)
class EvalSpec:
    corpus: tuple[Path, ...]
    models: tuple[str, ...]
    queries: tuple[EvalQuery, ...]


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


@dataclass
class ModelResult:
    model: str
    full: LegScore = field(default_factory=LegScore)
    vector: LegScore = field(default_factory=LegScore)
    answers: AnswerScore | None = None
    index_seconds: float = 0.0
    p50_ms: float = 0.0
    files: int = 0
    true_similarities: list[float] = field(default_factory=list)
    negative_similarities: list[float] = field(default_factory=list)
    error: str = ""


class EvalEmbedder(Protocol):
    """What the harness needs from an embedder."""

    @property
    def dim(self) -> int: ...

    def embed(
        self,
        texts: list[str],
        kind: EmbedKind = "doc",
        cpu: bool = False,
        stop_check: Callable[[], bool] | None = None,
    ) -> np.ndarray: ...


EmbedderFactory = Callable[[str], EvalEmbedder]


def _strings(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise EvaluationError(f"expected a list, got {value!r}")
    return tuple(str(v) for v in value)


def _query(item: object) -> EvalQuery:
    if not isinstance(item, dict) or not item.get("q"):
        raise EvaluationError(f"every query needs 'q': {item!r}")
    query = EvalQuery(
        str(item["q"]),
        _strings(item.get("expect")),
        _strings(item.get("not")),
        bool(item.get("expect_none", False)),
        _strings(item.get("answer_has")),
    )
    if query.positive == query.expect_none:
        raise EvaluationError(f"every query needs either 'expect' or 'expect_none': {item!r}")
    if query.answer_has and query.expect_none:
        raise EvaluationError(f"'answer_has' contradicts 'expect_none': {item!r}")
    return query


def load_spec(path: Path) -> EvalSpec:
    """Read ``queries.yaml``: ``corpus`` directories, ``models`` and ``queries``.

    A query has ``q`` and either ``expect`` (relevant path substrings) or ``expect_none: true``,
    plus optional ``not`` (path substrings that must not reach the top 5) and ``answer_has``
    (facts, as case-insensitive substrings, that a correct ``--ask`` answer contains).
    """
    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise EvaluationError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise EvaluationError("the evaluation file must be a mapping")
    queries = tuple(_query(item) for item in raw.get("queries") or [])
    if not queries:
        raise EvaluationError("no queries in the evaluation file")
    base = path.parent
    corpus = tuple(
        (base / str(c)).resolve() if not Path(str(c)).is_absolute() else Path(str(c))
        for c in raw.get("corpus") or []
    )
    if not corpus:
        raise EvaluationError("no corpus directories in the evaluation file")
    return EvalSpec(corpus, _strings(raw.get("models")), queries)


# ---------------------------------------------------------------------- pure metrics
def _norm(path: str) -> str:
    return path.replace("\\", "/").lower()


def _matches(path: str, patterns: Sequence[str]) -> bool:
    normed = _norm(path)
    return any(_norm(p) in normed for p in patterns)


def rank_of(paths: Sequence[str], expect: Sequence[str]) -> int:
    """1-based rank of the first result matching any expected substring, else 0."""
    for rank, path in enumerate(paths[:K], 1):
        if _matches(path, expect):
            return rank
    return 0


def ndcg_at(paths: Sequence[str], expect: Sequence[str], k: int = K) -> float:
    """Binary nDCG@k with one ideal hit per expected pattern.

    A pattern counts once, at the first result it matches, so a pattern matching two files
    cannot push the score above 1.
    """
    if not expect:
        return 0.0
    unmatched = [_norm(e) for e in expect]
    dcg = 0.0
    for rank, path in enumerate(paths[:k], 1):
        normed = _norm(path)
        hit = next((p for p in unmatched if p in normed), None)
        if hit is not None:
            unmatched.remove(hit)
            dcg += 1 / np.log2(rank + 1)
    ideal = sum(1 / np.log2(rank + 1) for rank in range(1, min(len(expect), k) + 1))
    return float(dcg / ideal)


def precision_at(paths: Sequence[str], expect: Sequence[str], k: int = TOP) -> float:
    """Share of the top ``k`` slots holding a relevant file."""
    return sum(_matches(p, expect) for p in paths[:k]) / k


def is_false_positive(strong: Sequence[str], query: EvalQuery, k: int = TOP) -> bool:
    """A query the corpus cannot answer got a strong result, or a forbidden path reached the top
    of the strong results. Weak results ("less relevant") are shown but vouch for nothing."""
    top = strong[:k]
    if query.expect_none and top:
        return True
    return any(_matches(p, query.not_expected) for p in top)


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


# ---------------------------------------------------------------------- weight sweep
SWEEP_VECTOR_WEIGHTS = (0.5, 0.6, 0.7, 0.8)  # keyword weight is 1 - this
SWEEP_MULTI_HIT_BONUSES = (0.0, 0.15, 0.3)
SWEEP_FILENAME_WEIGHTS = (0.3, 0.5, 0.8)


@dataclass(frozen=True)
class SweepCombo:
    """One setting of the ranking weights under test."""

    vector_weight: float
    multi_hit_bonus: float
    filename_weight: float

    @classmethod
    def of(cls, search: SearchSettings) -> "SweepCombo":
        return cls(search.vector_weight, search.multi_hit_bonus, search.filename_weight)

    def overrides(self) -> dict[str, float]:
        return {
            "vector_weight": self.vector_weight,
            "keyword_weight": round(1 - self.vector_weight, 6),
            "multi_hit_bonus": self.multi_hit_bonus,
            "filename_weight": self.filename_weight,
        }

    def label(self) -> str:
        return (
            f"v={self.vector_weight:.1f} k={1 - self.vector_weight:.1f} "
            f"hit={self.multi_hit_bonus:.2f} name={self.filename_weight:.1f}"
        )


SWEEP_GRID = tuple(
    SweepCombo(vector, bonus, name)
    for vector in SWEEP_VECTOR_WEIGHTS
    for bonus in SWEEP_MULTI_HIT_BONUSES
    for name in SWEEP_FILENAME_WEIGHTS
)


@dataclass(frozen=True)
class SweepRow:
    """A combination's score on all queries and on each half of the positive ones."""

    combo: SweepCombo
    score: LegScore
    even: LegScore  # positives at even positions (plus every negative)
    odd: LegScore
    is_default: bool = False


def split_halves(runs: Sequence[EvalRun]) -> tuple[list[EvalRun], list[EvalRun]]:
    """Positive queries alternate between the halves (deterministic); negatives join both."""
    even: list[EvalRun] = []
    odd: list[EvalRun] = []
    position = 0
    for run in runs:
        if run.query.positive:
            (even if position % 2 == 0 else odd).append(run)
            position += 1
        elif run.query.negative:
            even.append(run)
            odd.append(run)
    return even, odd


def sweep_rows(
    run_all: Callable[[SweepCombo], Sequence[EvalRun]],
    combos: Sequence[SweepCombo],
    default: SweepCombo,
) -> list[SweepRow]:
    """Score every combination, best first (nDCG@10, then MRR). ``run_all`` searches all queries
    under a combination; the metrics are the ones ``ldf eval`` uses."""
    rows: list[SweepRow] = []
    for combo in combos:
        runs = run_all(combo)
        even, odd = split_halves(runs)
        rows.append(
            SweepRow(combo, score_leg(runs), score_leg(even), score_leg(odd), combo == default)
        )
    return sorted(rows, key=lambda r: (-r.score.ndcg, -r.score.mrr))


def format_sweep(rows: Sequence[SweepRow]) -> str:
    header = (
        f"{'weights':<36} {'recall@10':>9} {'strong':>6} {'MRR':>6} {'nDCG@10':>7} {'P@5':>5} "
        f"{'FP':>5} {'nDCG even':>9} {'nDCG odd':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        label = row.combo.label() + (" *" if row.is_default else "")
        s = row.score
        lines.append(
            f"{label:<36} {s.recall:>9.2f} {s.strong_recall:>6.2f} {s.mrr:>6.3f} "
            f"{s.ndcg:>7.3f} {s.p_at_5:>5.2f} {s.fp_rate:>5.2f} "
            f"{row.even.ndcg:>9.3f} {row.odd.ndcg:>8.3f}"
        )
    lines.append("* = current defaults")
    return "\n".join(lines)


def percentiles(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    return [float(v) for v in np.percentile(np.asarray(values), PERCENTILES)]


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
    sourced = [1.0 if any(_matches(p, r.query.expect) for p in r.source_paths) else 0.0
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
_JUDGE_SCHEMA: dict[str, Any] = {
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


# ---------------------------------------------------------------------- harness
GatewayFactory = Callable[[StateStore, PowerGate], LlmGateway]
RerankerFactory = Callable[[StateStore], Reranker | None]


@dataclass
class _VectorRun:
    paths: list[str]
    similarities: dict[str, float]  # best chunk per file


class Evaluator:
    def __init__(
        self,
        settings: Settings,
        scope: ScopePolicy,
        embedder_factory: EmbedderFactory,
        workdir: Path,
        *,
        exclude: Sequence[Path] = (),
        ocr: OcrEngine | None = None,
        gateway_factory: GatewayFactory | None = None,
        reranker_factory: RerankerFactory | None = None,
        judge: bool = False,
    ) -> None:
        self._gateway_factory = gateway_factory  # set: also score the generated answers
        self._reranker_factory = reranker_factory  # set: Ask reranks, as with search.rerank
        self._judge = judge
        self._settings = settings
        self._scope = scope
        self._factory = embedder_factory
        self._workdir = workdir
        self._exclude = {_norm(str(p)) for p in exclude}  # the answer key must not be indexed
        self._ocr = ocr or NullOcr()  # scanned pages and photos need it to have any text

    def evaluate(self, model: str, spec: EvalSpec, reuse: bool = False) -> ModelResult:
        result = ModelResult(model)
        try:
            with self._open(model, spec, reuse, result) as (state, store, embedder):
                self._score(spec, state, store, embedder, result)
        except Exception as exc:  # one broken model must not abort the comparison
            logger.warning("eval: %s failed", model, exc_info=True)
            result.error = f"{type(exc).__name__}: {exc}"
        return result

    def sweep(
        self,
        model: str,
        spec: EvalSpec,
        combos: Sequence[SweepCombo] = SWEEP_GRID,
        reuse: bool = False,
    ) -> list[SweepRow]:
        """Index once, then re-run the full search leg under every ranking-weight combination."""
        with self._open(model, spec, reuse, ModelResult(model)) as (state, store, embedder):
            power = PowerGate(PowerSettings(), probe=lambda: True)
            power.update()
            base = self._for_model(model)

            def run(combo: SweepCombo) -> list[EvalRun]:
                search = base.search.model_copy(update=combo.overrides())
                settings = base.model_copy(update={"search": search})
                skill = SearchSkill(SkillContext(settings, state, store, embedder, power))
                return [self._full_run(skill, query) for query in spec.queries]

            return sweep_rows(run, combos, SweepCombo.of(base.search))

    @contextmanager
    def _open(
        self, model: str, spec: EvalSpec, reuse: bool, result: ModelResult
    ) -> Iterator[tuple[StateDb, LanceStore, EvalEmbedder]]:
        """The model's throw-away index, built unless ``reuse`` finds one."""
        embedder = self._factory(model)
        data_dir = self._workdir / _SAFE.sub("_", model)
        if data_dir.exists() and not reuse:
            shutil.rmtree(data_dir, ignore_errors=True)
        with StateDb(data_dir) as state:
            store = LanceStore(data_dir, state, model, dim=embedder.dim)
            if store.count() == 0:
                result.files, result.index_seconds = self._index(
                    spec, state, store, embedder, model
                )
            store.maintain()
            yield state, store, embedder

    @staticmethod
    def _full_run(skill: SearchSkill, query: EvalQuery) -> EvalRun:
        found = skill.search(query.text, limit=K)
        return EvalRun(query, [r.path for r in found], [r.path for r in found if not r.weak])

    def _index(
        self,
        spec: EvalSpec,
        state: StateStore,
        store: VectorStore,
        embedder: EvalEmbedder,
        model: str,
    ) -> tuple[int, float]:
        settings = self._for_model(model)
        projects = Projects(self._scope, settings.scope, roots=spec.corpus)
        extractors = ExtractorSet(
            ExtractContext(
                self._scope,
                settings.scope,
                chunking=settings.chunking,
                images=settings.images,
                ocr=self._ocr,
            )
        )
        indexer = Indexer(
            settings,
            state,
            store,
            embedder,
            extractors=extractors,
            projects=projects,
            scope=self._scope,
            classifier=DocTypeClassifierSet(settings.doctypes, settings.scope),
        )
        paths = [
            str(p) for root in spec.corpus for p in projects.iter_files([root])
            if _norm(str(p)) not in self._exclude
        ]  # fmt: skip
        started = time.perf_counter()
        batch = settings.chunking.worker_batch_files
        for start in range(0, len(paths), batch):
            indexer.process([QueueItem(p, "upsert", 0) for p in paths[start : start + batch]])
        return len(paths), time.perf_counter() - started

    def _score(
        self,
        spec: EvalSpec,
        state: StateStore,
        store: VectorStore,
        embedder: EvalEmbedder,
        result: ModelResult,
    ) -> None:
        power = PowerGate(PowerSettings(), probe=lambda: True)
        power.update()
        settings = self._for_model(result.model)
        skill = SearchSkill(SkillContext(settings, state, store, embedder, power))
        floor = settings.embedding.profile_for().min_similarity
        full_runs: list[EvalRun] = []
        vector_runs: list[EvalRun] = []
        timings: list[float] = []
        for query in spec.queries:
            started = time.perf_counter()
            full_runs.append(self._full_run(skill, query))
            timings.append((time.perf_counter() - started) * 1000)
            vector = self._vector_leg(store, embedder, query.text)
            above = [p for p in vector.paths if vector.similarities[p] >= floor]
            vector_runs.append(EvalRun(query, vector.paths, above))
            self._collect_similarities(query, vector, result)
        result.full = score_leg(full_runs)
        result.vector = score_leg(vector_runs)
        result.p50_ms = statistics.median(timings)
        if self._gateway_factory is not None:
            extras: dict[str, Any] = {"llm": self._gateway_factory(state, power)}
            reranker = self._reranker_factory(state) if self._reranker_factory else None
            if reranker is not None:
                extras[RERANKER_KEY] = reranker
            ctx = SkillContext(settings, state, store, embedder, power, extras=extras)
            result.answers = self._score_answers(spec, ctx)

    def _score_answers(self, spec: EvalSpec, ctx: SkillContext) -> AnswerScore:
        ask = AskSkill(ctx)
        runs: list[AnswerRun] = []
        for query in spec.queries:
            started = time.perf_counter()
            run = ask.prepare(query.text)
            for _ in run.deltas():
                pass
            seconds = time.perf_counter() - started
            answer = run.result
            judged = None
            if self._judge and not answer.not_found:
                judged = self._faithfulness(ctx, query, answer.answer, answer.sources)
            runs.append(
                AnswerRun(
                    query,
                    [s.path for s in answer.sources],
                    answer.answer,
                    answer.not_found,
                    len(answer.cited),
                    len(answer.invalid_citations),
                    seconds,
                    judged,
                )
            )
        return score_answers(runs)

    @staticmethod
    def _faithfulness(
        ctx: SkillContext, query: EvalQuery, answer: str, sources: Sequence[Source]
    ) -> float | None:
        gateway = ctx.extras["llm"]
        try:
            verdict = gateway.chat_json(
                judge_messages(query.text, answer, sources),
                _JUDGE_SCHEMA,
                ROLE_CHAT,
                local_only=True,
            )
        except (ProviderError, ChatBlockedError, NoChatModelError):
            logger.warning("eval: judge failed for %r", query.text, exc_info=True)
            return None
        return faithfulness_of(verdict.data)

    def _for_model(self, model: str) -> Settings:
        """The settings with ``model`` as the embedder, so its prefixes and floor apply."""
        # The eval compares local Ollama models, whatever embedder the user's index runs on.
        embedding = self._settings.embedding.model_copy(update={"model": model, "provider": None})
        return self._settings.model_copy(update={"embedding": embedding})

    def _vector_leg(self, store: VectorStore, embedder: EvalEmbedder, text: str) -> _VectorRun:
        vector = embedder.embed([text], kind="query")[0]
        cfg = self._settings.search
        rows = store.vector_search(
            CHUNKS, vector, ["path"], "", cfg.candidates, min_content_chars=cfg.min_content_chars
        )
        best: dict[str, float] = {}
        for row in rows:  # nearest first, so the first row of a file is its best chunk
            best.setdefault(row["path"], 1.0 - float(row["_distance"]))
        return _VectorRun(list(best), best)

    @staticmethod
    def _collect_similarities(query: EvalQuery, run: _VectorRun, result: ModelResult) -> None:
        """True hits: relevant files the vector leg found. Negatives: every other file in its top
        K, and everything returned for a query nothing should answer."""
        for path in run.paths[:K]:
            similarity = run.similarities[path]
            if query.positive and _matches(path, query.expect):
                result.true_similarities.append(similarity)
            else:
                result.negative_similarities.append(similarity)


# ---------------------------------------------------------------------- reports
def _leg_row(label: str, leg: LegScore) -> str:
    return (
        f"{label:<28} {leg.recall:>9.2f} {leg.strong_recall:>6.2f} {leg.mrr:>6.3f} "
        f"{leg.ndcg:>7.3f} {leg.p_at_5:>5.2f} {leg.fp_rate:>5.2f}"
    )


def format_results(results: Sequence[ModelResult]) -> str:
    """The comparison table used to choose the final models: the full pipeline per model, with
    the vector leg alone beneath it."""
    header = (
        f"{'model':<28} {'recall@10':>9} {'strong':>6} {'MRR':>6} {'nDCG@10':>7} {'P@5':>5} "
        f"{'FP':>5} "
        f"{'files':>6} {'index s':>8} {'p50 ms':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in sorted(results, key=lambda r: (r.error != "", -r.full.ndcg)):
        if r.error:
            lines.append(f"{r.model:<28} FAILED: {r.error}")
            continue
        lines.append(
            f"{_leg_row(r.model, r.full)} {r.files:>6} {r.index_seconds:>8.1f} {r.p50_ms:>7.0f}"
        )
        lines.append(_leg_row("  vector leg only", r.vector))
        if r.full.missed:
            lines.append("    missed: " + "; ".join(r.full.missed[:5]))
        if r.full.false_positives:
            lines.append("    false positives: " + "; ".join(r.full.false_positives[:5]))
    return "\n".join(lines)


def _percentile_row(label: str, values: Sequence[float]) -> str:
    cells = " ".join(f"{v:>6.3f}" for v in percentiles(values)) or "   (none)"
    return f"  {label:<12} {len(values):>4}  {cells}"


def format_calibration(results: Sequence[ModelResult]) -> str:
    """Cosine-similarity percentiles of true hits vs. negatives per model.

    A good similarity floor sits above most negatives and below most true hits; when the two
    ranges overlap heavily the model cannot tell them apart on similarity alone.
    """
    header = f"  {'':<12} {'n':>4}  " + " ".join(f"{'p' + str(p):>6}" for p in PERCENTILES)
    lines: list[str] = []
    for r in results:
        if r.error:
            continue
        lines += [r.model, header]
        lines.append(_percentile_row("true hits", r.true_similarities))
        lines.append(_percentile_row("negatives", r.negative_similarities))
    return "\n".join(lines)


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def format_answers(results: Sequence[ModelResult]) -> str:
    """The answer-quality table printed by ``ldf eval --ask``, plus what went wrong."""
    scored = [r for r in results if r.answers is not None and not r.error]
    header = (
        f"{'model':<28} {'sources':>7} {'facts':>6} {'cites':>6} {'NF ok':>7} "
        f"{'NF bad':>7} {'faith':>6} {'p50 s':>6} {'p90 s':>6}"
    )
    lines = [header, "-" * len(header)]
    for r in scored:
        a = r.answers
        assert a is not None
        lines.append(
            f"{r.model:<28} {_ratio(a.source_recall):>7} {_ratio(a.fact_hit_rate):>6} "
            f"{_ratio(a.citation_validity):>6} {_ratio(a.not_found_accuracy):>7} "
            f"{_ratio(a.false_refusal_rate):>7} {_ratio(a.faithfulness):>6} "
            f"{a.p50_seconds:>6.1f} {a.p90_seconds:>6.1f}"
        )
        for label, items in (
            ("expected file not in sources", a.no_source),
            ("facts missing", a.missed_facts),
            ("bad citations", a.bad_citations),
            ("answered but should be 'Not found'", a.answered_anyway),
            ("answered 'Not found' but answerable", a.wrongly_refused),
        ):
            if items:
                lines.append(f"    {label}: " + "; ".join(items[:5]))
    return "\n".join(lines)
