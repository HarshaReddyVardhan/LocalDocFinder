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

from localdoc_finder.application.doctypes.base import DocTypeClassifierSet
from localdoc_finder.application.evaluation.judge import (
    JUDGE_SCHEMA,
    AnswerRun,
    AnswerScore,
    faithfulness_of,
    judge_messages,
    score_answers,
)
from localdoc_finder.application.evaluation.spec import EvalSpec
from localdoc_finder.application.evaluation.sweep import (
    SWEEP_GRID,
    SweepCombo,
    SweepRow,
    sweep_rows,
)
from localdoc_finder.application.extraction.base import (
    ExtractContext,
    ExtractorSet,
    NullOcr,
    OcrEngine,
)
from localdoc_finder.application.indexing.indexer import Indexer
from localdoc_finder.application.llm.gateway import ChatBlockedError, LlmGateway, NoChatModelError
from localdoc_finder.application.llm.rag import Source
from localdoc_finder.application.ports.providers import EmbedKind, ProviderError
from localdoc_finder.application.ports.store import CHUNKS, QueueItem, StateStore, VectorStore
from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.projects import Projects
from localdoc_finder.application.scope import ScopePolicy
from localdoc_finder.application.search.rerank import RERANKER_KEY, Reranker
from localdoc_finder.application.settings import PowerSettings, Settings
from localdoc_finder.application.skills.ask import AskSkill
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.application.skills.search import SearchSkill
from localdoc_finder.domain.evaluation.metrics import (
    PERCENTILES,
    EvalRun,
    K,
    LegScore,
    matches,
    norm,
    percentiles,
    score_leg,
)
from localdoc_finder.domain.evaluation.query import EvalQuery
from localdoc_finder.domain.models.catalog import ROLE_CHAT
from localdoc_finder.infrastructure.store.lance import LanceStore
from localdoc_finder.infrastructure.store.sqlite import StateDb

logger = logging.getLogger(__name__)

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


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
        self._exclude = {norm(str(p)) for p in exclude}  # the answer key must not be indexed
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
            if norm(str(p)) not in self._exclude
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
                JUDGE_SCHEMA,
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
            if query.positive and matches(path, query.expect):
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
