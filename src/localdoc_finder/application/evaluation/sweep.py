"""The ranking-weight grid ``ldf eval --sweep`` searches, and how its rows are scored."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from localdoc_finder.application.settings import SearchSettings
from localdoc_finder.domain.evaluation.metrics import EvalRun, LegScore, score_leg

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
