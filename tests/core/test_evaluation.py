from pathlib import Path

import pytest
from PIL import Image
from tests.core.conftest import CHAT_MODELS, GPU
from tests.core.fakes import FakeEmbedder, FakeReranker
from tests.core.providers.fakes import FakeOllamaClient

from localdoc_finder.application.evaluation.judge import AnswerScore
from localdoc_finder.application.evaluation.spec import EvalSpec
from localdoc_finder.application.evaluation.sweep import SweepCombo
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
from localdoc_finder.domain.evaluation.metrics import LegScore
from localdoc_finder.domain.evaluation.query import EvalQuery
from localdoc_finder.domain.models.catalog import load_catalog
from localdoc_finder.entrypoints.evaluation import (
    Evaluator,
    ModelResult,
    format_answers,
    format_calibration,
    format_results,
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


def test_format_answers_shows_na_and_problems() -> None:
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


class TestSweepRunner:
    def test_the_evaluator_sweeps_a_real_index_offline(self, tmp_path: Path, corpus: Path) -> None:
        spec = EvalSpec(
            (corpus,), ("fake",), (EvalQuery("water the tomato plants", ("gardening.md",)),)
        )
        combos = [SweepCombo(0.7, 0.15, 0.5), SweepCombo(0.5, 0.3, 0.8)]
        rows = make_evaluator(tmp_path).sweep("fake", spec, combos)
        assert {r.combo for r in rows} == set(combos)
        assert all(r.score.recall == 1.0 for r in rows)
        assert [r.is_default for r in rows].count(True) == 1
