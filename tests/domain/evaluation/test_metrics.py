import math

import pytest

from localdoc_finder.domain.evaluation.metrics import (
    EvalRun,
    K,
    is_false_positive,
    ndcg_at,
    percentiles,
    precision_at,
    rank_of,
    score_leg,
)
from localdoc_finder.domain.evaluation.query import EvalQuery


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


def test_recall_window_is_ten() -> None:
    assert K == 10
