from pathlib import Path

import pytest

from localdoc_finder.application.evaluation.spec import EvaluationError, load_spec
from localdoc_finder.domain.evaluation.query import EvalQuery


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
