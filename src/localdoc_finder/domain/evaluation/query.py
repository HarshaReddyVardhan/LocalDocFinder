"""One evaluation query: what to ask and what a right answer looks like."""

from dataclasses import dataclass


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
