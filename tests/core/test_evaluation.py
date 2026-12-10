import math
from pathlib import Path

import pytest
from PIL import Image
from tests.core.conftest import CHAT_MODELS, GPU
from tests.core.fakes import FakeEmbedder, FakeReranker
from tests.core.providers.fakes import FakeOllamaClient

from localdoc_finder.application.llm.gateway import LlmGateway
from localdoc_finder.application.llm.rag import NOT_FOUND
from localdoc_finder.application.models.registry import ModelRegistry
from localdoc_finder.application.power import PowerGate
from localdoc_finder.application.scope import ScopePolicy
from localdoc_finder.application.settings import (
    EmbeddingProfile,
    EmbeddingSettings,
    ScopeSettings,
    Settings,
)
from localdoc_finder.domain.models.catalog import load_catalog
from localdoc_finder.entrypoints import evaluation as ev
from localdoc_finder.entrypoints.evaluation import (
    SWEEP_GRID,
    AnswerRun,
    AnswerScore,
    EvalQuery,
    EvalRun,
    EvalSpec,
    EvaluationError,
    Evaluator,
    LegScore,
    ModelResult,
    SweepCombo,
    facts_found,
    faithfulness_of,
    format_answers,
    format_calibration,
    format_results,
    format_sweep,
    is_false_positive,
    load_spec,
    ndcg_at,
    percentiles,
    precision_at,
    rank_of,
    score_answers,
    score_leg,
    split_halves,
    sweep_rows,
)
from localdoc_finder.infrastructure.providers.ollama import OllamaProvider
from localdoc_finder.infrastructure.store.sqlite import StateDb


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "payments.py").write_text(
        "def retry_failed_payments(order):\n"
        "    # retry charging the credit card after a failure\n"
        "    return 1\n",
        encoding="utf-8",
    )
    (root / "gardening.md").write_text(
        "# Gardening\n\nWater the tomato plants every morning.\n", encoding="utf-8"
    )
    (root / "answers.md").write_text(
        "# Answer key\n\nretry failed payments -> payments.py\n", encoding="utf-8"
    )
    return root


def settings_and_scope() -> tuple[Settings, ScopePolicy]:
    scope_settings = ScopeSettings(
        blocked_dirs=ScopeSettings().blocked_dirs - {"appdata"}, file_types="everything"
    )
    return Settings(scope=scope_settings), ScopePolicy(scope_settings)


def make_evaluator(tmp_path: Path, factory=None, exclude=()):  # type: ignore[no-untyped-def]
    settings, scope = settings_and_scope()
    return Evaluator(
        settings,
        scope,
        factory or (lambda _model: FakeEmbedder()),
        tmp_path / "eval",
        exclude=exclude,
    )


class TestRank:
    def test_first_matching_result_wins_and_separators_are_equivalent(self) -> None:
        paths = ["D:\\a\\x.py", "D:\\a\\core\\scope.py", "D:\\a\\y.py"]
        assert rank_of(paths, ["core/scope.py"]) == 2
        assert rank_of(paths, ["CORE\\SCOPE.PY", "y.py"]) == 2
        assert rank_of(paths, ["nope"]) == 0

    def test_only_the_top_k_count(self) -> None:
        paths = [f"f{i}.py" for i in range(20)]
        assert rank_of(paths, ["f9.py"]) == 10
        assert rank_of(paths, ["f10.py"]) == 0


class TestMetrics:
    def test_ndcg_rewards_early_hits_and_counts_each_pattern_once(self) -> None:
        assert ndcg_at(["a.py", "x.py"], ["a.py"]) == pytest.approx(1.0)
        assert ndcg_at(["x.py", "a.py"], ["a.py"]) == pytest.approx(1 / math.log2(3))
        assert ndcg_at(["a.py", "sub/a.py"], ["a.py"]) == pytest.approx(1.0)  # not above 1
        assert ndcg_at(["b.py", "a.py"], ["a.py", "b.py"]) == pytest.approx(1.0)
        assert ndcg_at(["x.py"], ["a.py"]) == 0.0
        assert ndcg_at(["a.py"], []) == 0.0

    def test_ndcg_ignores_results_past_k(self) -> None:
        paths = [f"f{i}.py" for i in range(12)]
        assert ndcg_at(paths, ["f11.py"]) == 0.0

    def test_precision_counts_relevant_slots_in_the_top_five(self) -> None:
        assert precision_at(["a.py", "b.py", "x", "y", "z", "a2.py"], ["a", "b.py"]) == 0.4

    def test_a_query_nothing_answers_is_a_false_positive_when_anything_returns(self) -> None:
        none = EvalQuery("cookie recipe", expect_none=True)
        assert is_false_positive(["x.py"], none)
        assert not is_false_positive([], none)

    def test_a_forbidden_path_in_the_top_five_is_a_false_positive(self) -> None:
        query = EvalQuery("rent", ("lease.pdf",), ("scan_0042.pdf",))
        assert is_false_positive(["lease.pdf", "D:\\docs\\SCAN_0042.pdf"], query)
        assert not is_false_positive(["lease.pdf", "a", "b", "c", "d", "scan_0042.pdf"], query)

    def test_score_leg_averages_positives_and_rates_negatives(self) -> None:
        runs = [
            EvalRun(EvalQuery("hit", ("a.py",)), ["a.py"], ["a.py"]),
            EvalRun(EvalQuery("miss", ("b.py",), ("junk",)), ["junk.pdf"], ["junk.pdf"]),
            EvalRun(EvalQuery("nothing", expect_none=True), ["a.py"], ["a.py"]),
            EvalRun(EvalQuery("clean", expect_none=True), [], []),
        ]
        leg = score_leg(runs)
        assert leg.recall == 0.5
        assert leg.mrr == 0.5
        assert leg.ndcg == pytest.approx(0.5)
        assert leg.p_at_5 == pytest.approx(0.1)
        assert leg.missed == ["miss"]
        assert leg.false_positives == ["miss", "nothing"]
        assert leg.fp_rate == pytest.approx(2 / 3)

    def test_weak_results_are_ranked_but_never_count_as_false_positives(self) -> None:
        runs = [
            EvalRun(EvalQuery("nothing", expect_none=True), ["a.py"], []),
            EvalRun(EvalQuery("rent", ("lease.pdf",), ("scan.pdf",)), ["scan.pdf", "lease.pdf"],
                    ["lease.pdf"]),
        ]  # fmt: skip
        leg = score_leg(runs)
        assert leg.false_positives == []
        assert leg.mrr == 0.5  # ranking still sees the weak scan above the lease

    def test_strong_recall_counts_only_vouched_for_results(self) -> None:
        runs = [
            EvalRun(EvalQuery("a", ("a.py",)), ["a.py"], ["a.py"]),
            EvalRun(EvalQuery("b", ("b.py",)), ["x.py", "b.py"], ["x.py"]),  # b.py shown weak
        ]
        leg = score_leg(runs)
        assert leg.recall == 1.0
        assert leg.strong_recall == 0.5

    def test_percentiles(self) -> None:
        assert percentiles([]) == []
        assert percentiles([0.0, 1.0])[2] == pytest.approx(0.5)


class TestSpec:
    def write(self, tmp_path: Path, text: str) -> Path:
        path = tmp_path / "queries.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_loads_relative_corpus_models_and_queries(self, tmp_path: Path) -> None:
        spec = load_spec(
            self.write(
                tmp_path,
                "corpus: [../src]\nmodels: [a, b]\nqueries:\n  - q: hello\n    expect: [x.py]\n",
            )
        )
        assert spec.corpus == ((tmp_path / "../src").resolve(),)
        assert spec.models == ("a", "b")
        assert spec.queries == (EvalQuery("hello", ("x.py",)),)

    def test_loads_negative_queries(self, tmp_path: Path) -> None:
        spec = load_spec(
            self.write(
                tmp_path,
                "corpus: [x]\nqueries:\n"
                "  - q: rent\n    expect: [lease.pdf]\n    not: [scan.pdf]\n"
                "  - q: cookies\n    expect_none: true\n",
            )
        )
        assert spec.queries == (
            EvalQuery("rent", ("lease.pdf",), ("scan.pdf",)),
            EvalQuery("cookies", expect_none=True),
        )
        assert [q.negative for q in spec.queries] == [True, True]
        assert [q.positive for q in spec.queries] == [True, False]

    def test_absolute_corpus_paths_are_kept(self, tmp_path: Path) -> None:
        absolute = tmp_path / "abs"
        spec = load_spec(
            self.write(
                tmp_path,
                f"corpus: ['{absolute.as_posix()}']\nqueries:\n  - q: a\n    expect: [b]\n",
            )
        )
        assert spec.corpus == (absolute,)

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("- a list\n", "must be a mapping"),
            ("corpus: [x]\nqueries: []\n", "no queries"),
            ("corpus: [x]\nqueries:\n  - q: a\n", "either 'expect' or 'expect_none'"),
            (
                "corpus: [x]\nqueries:\n  - q: a\n    expect: [b]\n    expect_none: true\n",
                "either 'expect' or 'expect_none'",
            ),
            ("corpus: [x]\nqueries:\n  - expect: [b]\n", "needs 'q'"),
            ("corpus: [x]\nqueries:\n  - q: a\n    expect: b.py\n", "expected a list"),
            ("queries:\n  - q: a\n    expect: [b]\n", "no corpus"),
            ("corpus: [x\n", "cannot read"),
        ],
    )
    def test_invalid_specs(self, tmp_path: Path, text: str, message: str) -> None:
        with pytest.raises(EvaluationError, match=message):
            load_spec(self.write(tmp_path, text))

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(EvaluationError, match="cannot read"):
            load_spec(tmp_path / "nope.yaml")


class TestEvaluator:
    def spec(self, corpus: Path) -> EvalSpec:
        return EvalSpec(
            (corpus,),
            ("fake",),
            (
                EvalQuery("retry failed payments after a credit card failure", ("payments.py",)),
                EvalQuery("water the tomato plants", ("gardening.md",)),
                EvalQuery("something nobody wrote", ("does-not-exist.py",)),
                EvalQuery("how to bake sourdough bread", expect_none=True),
                EvalQuery("tomato plants", ("gardening.md",), ("payments.py",)),
            ),
        )

    def test_scores_recall_precision_and_speed(self, tmp_path: Path, corpus: Path) -> None:
        result = make_evaluator(tmp_path).evaluate("fake", self.spec(corpus))
        assert result.error == ""
        assert result.files == 3
        assert result.full.recall == pytest.approx(3 / 4)
        assert result.full.mrr > 0.6
        assert 0 < result.full.ndcg <= result.full.recall
        assert result.full.p_at_5 > 0
        assert result.full.missed == ["something nobody wrote"]
        # Without a relevance floor, search always returns something.
        assert "how to bake sourdough bread" in result.full.false_positives
        assert result.index_seconds >= 0
        assert result.p50_ms >= 0

    def test_the_vector_leg_is_scored_on_its_own(self, tmp_path: Path, corpus: Path) -> None:
        result = make_evaluator(tmp_path).evaluate("fake", self.spec(corpus))
        assert result.vector.recall == pytest.approx(3 / 4)
        # An unknown model has no floor: every neighbour counts as an answer.
        assert "how to bake sourdough bread" in result.vector.false_positives

    def test_the_models_own_floor_judges_its_vector_leg(self, tmp_path: Path, corpus: Path) -> None:
        settings, scope = settings_and_scope()
        strict = EmbeddingProfile(min_similarity=0.99)
        settings = settings.model_copy(
            update={
                "embedding": settings.embedding.model_copy(update={"profiles": {"fake": strict}})
            }
        )
        evaluator = Evaluator(settings, scope, lambda _m: FakeEmbedder(), tmp_path / "eval")
        result = evaluator.evaluate("fake", self.spec(corpus))
        assert "how to bake sourdough bread" not in result.vector.false_positives
        assert result.vector.recall == pytest.approx(3 / 4)  # ranking ignores the floor

    def test_similarities_are_collected_for_calibration(self, tmp_path: Path, corpus: Path) -> None:
        result = make_evaluator(tmp_path).evaluate("fake", self.spec(corpus))
        assert result.true_similarities
        assert result.negative_similarities
        assert all(-1.0 <= s <= 1.0 for s in result.true_similarities)
        assert min(result.true_similarities) > min(result.negative_similarities)

    def test_ocr_is_passed_to_the_extractors(self, tmp_path: Path, corpus: Path) -> None:
        class SeeingOcr:
            def available(self) -> bool:
                return True

            def ocr_image(self, image: object) -> str:
                return "a photo of tomato plants in the garden"

            def ocr_lines(self, image: object) -> list[str]:
                return [self.ocr_image(image)]

        Image.new("RGB", (400, 300), (40, 160, 60)).save(corpus / "IMG_1.jpg")
        settings, scope = settings_and_scope()
        evaluator = Evaluator(
            settings, scope, lambda _m: FakeEmbedder(), tmp_path / "eval", ocr=SeeingOcr()
        )
        spec = EvalSpec((corpus,), ("fake",), (EvalQuery("tomato garden photo", ("IMG_1",)),))
        assert evaluator.evaluate("fake", spec).full.recall == 1.0

    def test_the_answer_key_is_excluded_from_the_corpus(self, tmp_path: Path, corpus: Path) -> None:
        evaluator = make_evaluator(tmp_path, exclude=[corpus / "answers.md"])
        assert evaluator.evaluate("fake", self.spec(corpus)).files == 2

    def test_reusing_an_index_skips_reindexing(self, tmp_path: Path, corpus: Path) -> None:
        embedder = FakeEmbedder()
        evaluator = make_evaluator(tmp_path, factory=lambda _m: embedder)
        evaluator.evaluate("fake", self.spec(corpus))
        calls = len(embedder.calls)
        again = evaluator.evaluate("fake", self.spec(corpus), reuse=True)
        assert again.files == 0
        # Only query embeddings: five queries, each through the full pipeline and the vector leg.
        assert len(embedder.calls) - calls == 10

    def test_a_fresh_run_rebuilds_the_index(self, tmp_path: Path, corpus: Path) -> None:
        evaluator = make_evaluator(tmp_path)
        evaluator.evaluate("fake", self.spec(corpus))
        assert evaluator.evaluate("fake", self.spec(corpus)).files == 3

    def test_a_broken_model_is_reported_not_raised(self, tmp_path: Path, corpus: Path) -> None:
        def factory(model: str) -> FakeEmbedder:
            if model == "bad":
                raise RuntimeError("model not pulled")
            return FakeEmbedder()

        evaluator = make_evaluator(tmp_path, factory=factory)
        bad = evaluator.evaluate("bad", self.spec(corpus))
        assert bad.error == "RuntimeError: model not pulled"
        assert evaluator.evaluate("good", self.spec(corpus)).error == ""

    def test_model_names_become_safe_directory_names(self, tmp_path: Path, corpus: Path) -> None:
        make_evaluator(tmp_path).evaluate("qwen3-embedding:0.6b", self.spec(corpus))
        assert (tmp_path / "eval" / "qwen3-embedding_0.6b").is_dir()


def test_format_results_sorts_by_quality_and_lists_failures() -> None:
    table = format_results(
        [
            ModelResult(
                "weak",
                full=LegScore(recall=0.5, mrr=0.2, ndcg=0.3, missed=["q1"]),
                files=10,
                index_seconds=3.0,
                p50_ms=40,
            ),
            ModelResult(
                "strong",
                full=LegScore(recall=0.9, mrr=0.7, ndcg=0.8, false_positives=["junk q"]),
                vector=LegScore(recall=0.8),
                files=10,
                index_seconds=5.0,
                p50_ms=60,
            ),
            ModelResult("broken", error="RuntimeError: not pulled"),
        ]
    )
    lines = table.splitlines()
    assert lines[0].startswith("model")
    assert "nDCG@10" in lines[0]
    order = [ln.split()[0] for ln in lines[2:] if not ln.startswith(" ")]
    assert order == ["strong", "weak", "broken"]
    assert lines[3].startswith("  vector leg only")
    assert "FAILED: RuntimeError: not pulled" in table
    assert "missed: q1" in table
    assert "false positives: junk q" in table
    assert ev.K == 10


def test_format_calibration_prints_percentiles_per_model() -> None:
    report = format_calibration(
        [
            ModelResult("m", true_similarities=[0.6, 0.7], negative_similarities=[]),
            ModelResult("broken", error="x"),
        ]
    )
    lines = report.splitlines()
    assert lines[0] == "m"
    assert "p50" in lines[1]
    assert lines[2].split()[:3] == ["true", "hits", "2"]
    assert "0.650" in lines[2]
    assert "(none)" in lines[3]
    assert "broken" not in report


def run_of(
    query: EvalQuery,
    sources: tuple[str, ...] = (),
    answer: str = "",
    *,
    cited: int = 1,
    invalid: int = 0,
    seconds: float = 1.0,
    faithfulness: float | None = None,
) -> AnswerRun:
    return AnswerRun(
        query, sources, answer, answer.startswith(NOT_FOUND), cited, invalid, seconds, faithfulness
    )


class TestAnswerSpec:
    def test_answer_has_is_loaded(self, tmp_path: Path) -> None:
        path = tmp_path / "q.yaml"
        path.write_text(
            "corpus: [x]\nqueries:\n  - q: a\n    expect: [b]\n    answer_has: [one, Two]\n",
            encoding="utf-8",
        )
        assert load_spec(path).queries[0].answer_has == ("one", "Two")

    def test_answer_has_with_expect_none_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "q.yaml"
        path.write_text(
            "corpus: [x]\nqueries:\n  - q: a\n    expect_none: true\n    answer_has: [x]\n",
            encoding="utf-8",
        )
        with pytest.raises(EvaluationError, match="contradicts"):
            load_spec(path)


class TestAnswerMetrics:
    def test_facts_ignore_case_and_whitespace(self) -> None:
        assert facts_found("Backoff  is\nExponential", ["backoff is exponential", "jitter"]) == 1

    def test_scores_every_metric(self) -> None:
        good = EvalQuery("retry", ("payments.py",), answer_has=("backoff", "jitter"))
        lost = EvalQuery("rent", ("lease.pdf",), answer_has=("1200",))
        nothing = EvalQuery("cookies", expect_none=True)
        invented = EvalQuery("tax", expect_none=True)
        score = score_answers(
            [
                run_of(good, ("D:/a/payments.py",), "Backoff [1]", seconds=1.0, faithfulness=1.0),
                run_of(lost, ("D:/a/other.md",), NOT_FOUND, cited=0, seconds=2.0),
                run_of(nothing, (), NOT_FOUND, cited=0, seconds=3.0),
                run_of(invented, ("x",), "It is 5% [1] [9]", invalid=1, seconds=4.0),
            ]
        )
        assert score.queries == 4
        assert score.source_recall == 0.5
        assert score.no_source == ["rent"]
        assert score.fact_hit_rate == pytest.approx(0.25)  # 1 of 2 facts, then 0 of 1
        assert score.missed_facts == ["retry", "rent"]
        assert score.citation_validity == 0.5  # the invented [9] fails the second answer
        assert score.bad_citations == ["tax"]
        assert score.not_found_accuracy == 0.5
        assert score.answered_anyway == ["tax"]
        assert score.false_refusal_rate == 0.5
        assert score.wrongly_refused == ["rent"]
        assert score.faithfulness == 1.0
        assert score.p50_seconds == pytest.approx(2.5)
        assert score.p90_seconds == pytest.approx(3.7)

    def test_an_answer_citing_nothing_is_invalid(self) -> None:
        query = EvalQuery("q", ("a.py",))
        assert score_answers([run_of(query, ("a.py",), "text", cited=0)]).citation_validity == 0.0

    def test_unmeasurable_metrics_are_none_not_zero(self) -> None:
        score = score_answers([run_of(EvalQuery("q", ("a.py",)), ("a.py",), "ok [1]")])
        assert score.fact_hit_rate is None
        assert score.not_found_accuracy is None
        assert score.faithfulness is None
        assert score_answers([]) == AnswerScore()

    @pytest.mark.parametrize(
        ("verdict", "expected"),
        [
            ({"total_claims": 4, "supported_claims": 3}, 0.75),
            ({"total_claims": 2, "supported_claims": 9}, 1.0),
            ({"total_claims": 0, "supported_claims": 0}, None),
            ({"total_claims": "x", "supported_claims": 1}, None),
            ({"total_claims": 2, "supported_claims": -1}, None),
            ("garbage", None),
        ],
    )
    def test_faithfulness_validates_the_judge(
        self, verdict: object, expected: float | None
    ) -> None:
        assert faithfulness_of(verdict) == expected

    def test_format_answers_shows_na_and_problems(self) -> None:
        score = AnswerScore(
            queries=2,
            source_recall=1.0,
            no_source=[],
            missed_facts=["retry"],
            wrongly_refused=["rent"],
        )
        table = format_answers(
            [
                ModelResult("m", answers=score),
                ModelResult("plain"),
                ModelResult("broken", error="x"),
            ]
        )
        assert "n/a" in table
        assert "facts missing: retry" in table
        assert "answered 'Not found' but answerable: rent" in table
        assert "plain" not in table
        assert "broken" not in table


class TestAskEvaluation:
    def evaluator(
        self, tmp_path: Path, reply: list[str], verdict: str = "", judge: bool = False
    ) -> tuple[Evaluator, FakeOllamaClient]:
        client = FakeOllamaClient(models={k: dict(v) for k, v in CHAT_MODELS.items()})
        client.chat_reply = reply
        if verdict:
            client.chat_json_reply = verdict
        provider = OllamaProvider(EmbeddingSettings(), client=client, sleep=lambda _s: None)

        def gateway(state: StateDb, power: PowerGate) -> LlmGateway:
            registry = ModelRegistry(
                load_catalog(), [provider], state, hardware_probe=lambda: GPU,
                pinned_embed=EmbeddingSettings().model,
            )  # fmt: skip
            return LlmGateway(Settings().chat, registry, provider, state, power)

        settings, scope = settings_and_scope()
        evaluator = Evaluator(
            settings, scope, lambda _m: FakeEmbedder(), tmp_path / "eval",
            gateway_factory=gateway, judge=judge,
        )  # fmt: skip
        return evaluator, client

    def spec(self, corpus: Path) -> EvalSpec:
        return EvalSpec(
            (corpus,),
            ("fake",),
            (
                EvalQuery(
                    "retry failed payments after a credit card failure",
                    ("payments.py",),
                    answer_has=("retry",),
                ),
                EvalQuery("how to bake sourdough bread", expect_none=True),
            ),
        )

    def test_scores_the_generated_answers(self, tmp_path: Path, corpus: Path) -> None:
        evaluator, _ = self.evaluator(tmp_path, ["We retry failed payments [1]."])
        result = evaluator.evaluate("fake", self.spec(corpus))
        assert result.error == ""
        answers = result.answers
        assert answers is not None
        assert answers.source_recall == 1.0
        assert answers.fact_hit_rate == 1.0
        assert answers.citation_validity == 1.0
        assert answers.not_found_accuracy == 0.0  # the fake model answers the bread question
        assert answers.faithfulness is None  # no judge asked
        assert answers.p50_seconds >= 0

    def test_a_refusing_model_gets_credit_only_on_unanswerable_questions(
        self, tmp_path: Path, corpus: Path
    ) -> None:
        evaluator, _ = self.evaluator(tmp_path, [NOT_FOUND])
        answers = evaluator.evaluate("fake", self.spec(corpus)).answers
        assert answers is not None
        assert answers.not_found_accuracy == 1.0
        assert answers.false_refusal_rate == 1.0
        assert answers.fact_hit_rate == 0.0

    def test_the_judge_scores_faithfulness_locally(self, tmp_path: Path, corpus: Path) -> None:
        verdict = '{"total_claims": 4, "supported_claims": 3}'
        evaluator, client = self.evaluator(tmp_path, ["We retry [1]."], verdict, judge=True)
        answers = evaluator.evaluate("fake", self.spec(corpus)).answers
        assert answers is not None
        assert answers.faithfulness == 0.75
        assert sum(kind == "chat" for kind, _ in client.calls) == 4  # 2 answers + 2 judgements

    def test_ask_reranks_when_a_reranker_is_given(self, tmp_path: Path, corpus: Path) -> None:
        evaluator, _ = self.evaluator(tmp_path, ["We retry failed payments [1]."])
        reranker = FakeReranker()
        settings = evaluator._settings
        evaluator._settings = settings.model_copy(
            update={"search": settings.search.model_copy(update={"rerank": True})}
        )
        evaluator._reranker_factory = lambda _state: reranker
        answers = evaluator.evaluate("fake", self.spec(corpus)).answers
        assert answers is not None
        assert [query for query, _texts, _cpu in reranker.calls] == [
            q.text for q in self.spec(corpus).queries
        ]

    def test_answers_are_skipped_without_a_gateway(self, tmp_path: Path, corpus: Path) -> None:
        assert make_evaluator(tmp_path).evaluate("fake", self.spec(corpus)).answers is None


class TestSweep:
    def test_the_grid_is_small_and_pairs_the_weights(self) -> None:
        assert 30 <= len(SWEEP_GRID) <= 60
        assert len(set(SWEEP_GRID)) == len(SWEEP_GRID)
        assert SweepCombo.of(Settings().search) in SWEEP_GRID
        overrides = SWEEP_GRID[0].overrides()
        assert overrides["vector_weight"] + overrides["keyword_weight"] == pytest.approx(1.0)

    def test_halves_alternate_positives_and_share_negatives(self) -> None:
        def run(text: str, **kw: object) -> EvalRun:
            return EvalRun(EvalQuery(text, **kw), [], [])  # type: ignore[arg-type]

        runs = [
            run("a", expect=("a",)),
            run("none", expect_none=True),
            run("b", expect=("b",)),
            run("c", expect=("c",)),
        ]
        even, odd = split_halves(runs)
        assert [r.query.text for r in even] == ["a", "none", "c"]
        assert [r.query.text for r in odd] == ["none", "b"]

    def test_rows_are_sorted_best_first_and_mark_the_defaults(self) -> None:
        good, bad = SweepCombo(0.7, 0.15, 0.5), SweepCombo(0.5, 0.0, 0.3)
        q = EvalQuery("q", ("hit.txt",))

        def run_all(combo: SweepCombo) -> list[EvalRun]:
            paths = ["hit.txt"] if combo == good else ["x.txt", "hit.txt"]
            return [EvalRun(q, paths, paths)]

        rows = sweep_rows(run_all, [bad, good], default=bad)
        assert [r.combo for r in rows] == [good, bad]
        assert [r.is_default for r in rows] == [False, True]
        table = format_sweep(rows)
        assert "v=0.5 k=0.5 hit=0.00 name=0.3 *" in table
        assert "* = current defaults" in table

    def test_the_evaluator_sweeps_a_real_index_offline(self, tmp_path: Path, corpus: Path) -> None:
        spec = EvalSpec(
            (corpus,), ("fake",), (EvalQuery("water the tomato plants", ("gardening.md",)),)
        )
        combos = [SweepCombo(0.7, 0.15, 0.5), SweepCombo(0.5, 0.3, 0.8)]
        rows = make_evaluator(tmp_path).sweep("fake", spec, combos)
        assert {r.combo for r in rows} == set(combos)
        assert all(r.score.recall == 1.0 for r in rows)
        assert [r.is_default for r in rows].count(True) == 1
