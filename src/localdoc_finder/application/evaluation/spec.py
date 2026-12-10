"""The ``ldf eval`` spec: ``queries.yaml`` read into queries, corpus directories and models."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from localdoc_finder.domain.errors import LdfError
from localdoc_finder.domain.evaluation.query import EvalQuery


class EvaluationError(LdfError, ValueError):
    """The evaluation spec is invalid."""


@dataclass(frozen=True)
class EvalSpec:
    corpus: tuple[Path, ...]
    models: tuple[str, ...]
    queries: tuple[EvalQuery, ...]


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
