import pytest

from localdoc_finder.application.evaluation.sweep import (
    SWEEP_GRID,
    SweepCombo,
    format_sweep,
    split_halves,
    sweep_rows,
)
from localdoc_finder.application.settings import Settings
from localdoc_finder.domain.evaluation.metrics import EvalRun
from localdoc_finder.domain.evaluation.query import EvalQuery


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
