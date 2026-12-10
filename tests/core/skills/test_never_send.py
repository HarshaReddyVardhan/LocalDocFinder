from tests.core.conftest import Env

from localdoc_finder.application.llm.cloud_rerank import prepare_for_cloud
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.search.retrieval import Candidate
from localdoc_finder.application.settings import PrivacySettings
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.application.skills.never_send import (
    is_never_send,
    privacy_of,
    without_never_send,
)


def _protect(ctx: SkillContext, env: Env) -> None:
    ctx.extras["privacy"] = PrivacyFilter(
        PrivacySettings(never_send_globs=("**/private/**",)), env.scope
    )


def _candidates() -> list[Candidate]:
    paths = ["D:/p/a.txt", "D:/p/private/b.txt", "D:/p/private/b.txt", "D:/p/c.txt"]
    return [Candidate({"text": f"h\n{i}", "path": p}, 1.0 - i / 10) for i, p in enumerate(paths)]


def test_without_a_privacy_filter_nothing_is_private(skill_ctx: SkillContext) -> None:
    assert privacy_of(skill_ctx) is None
    assert not is_never_send(skill_ctx, "D:/p/private/b.txt")
    kept, withheld = without_never_send(skill_ctx, _candidates())
    assert len(kept) == 4 and withheld == 0


def test_a_never_send_path_is_refused(skill_ctx: SkillContext, env: Env) -> None:
    _protect(skill_ctx, env)
    assert privacy_of(skill_ctx) is not None
    assert is_never_send(skill_ctx, "D:/p/private/b.txt")
    assert not is_never_send(skill_ctx, "D:/p/a.txt")
    assert is_never_send(skill_ctx, "D:/p/notes/.env")  # secrets are never sent, whatever the globs


def test_held_back_files_are_counted_once_per_file(skill_ctx: SkillContext, env: Env) -> None:
    _protect(skill_ctx, env)
    kept, withheld = without_never_send(skill_ctx, _candidates())
    assert [c.row["path"] for c in kept] == ["D:/p/a.txt", "D:/p/c.txt"]
    assert withheld == 1


def test_preparing_without_a_rerank_only_filters(skill_ctx: SkillContext, env: Env) -> None:
    _protect(skill_ctx, env)
    prepared = prepare_for_cloud(skill_ctx, "q", _candidates(), rerank=False)
    assert [c.row["path"] for c in prepared.candidates] == ["D:/p/a.txt", "D:/p/c.txt"]
    assert (prepared.withheld, prepared.plan, prepared.ranked) == (1, None, 0)


def test_preparing_with_no_cloud_reranker_keeps_the_retrieval_order(
    skill_ctx: SkillContext, env: Env
) -> None:
    _protect(skill_ctx, env)
    prepared = prepare_for_cloud(skill_ctx, "q", _candidates())
    assert [c.row["path"] for c in prepared.candidates] == ["D:/p/a.txt", "D:/p/c.txt"]
    assert (prepared.withheld, prepared.plan, prepared.ranked) == (1, None, 0)
