import pytest

from localdoc_finder.application.evaluation.judge import (
    AnswerRun,
    AnswerScore,
    facts_found,
    faithfulness_of,
    score_answers,
)
from localdoc_finder.application.llm.rag import NOT_FOUND
from localdoc_finder.domain.evaluation.query import EvalQuery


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
