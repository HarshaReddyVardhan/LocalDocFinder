import math

import pytest
from tests.core.conftest import Chat, Env
from tests.core.fakes import FakeReranker

from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.ports.store import CHAT_LOCK
from localdoc_finder.application.search.rerank import (
    LOGPROB_FLOOR,
    RERANKER_KEY,
    Reranker,
    rerank,
    rerank_candidates,
    rerank_for,
    yes_no_score,
)
from localdoc_finder.application.search.retrieval import Candidate
from localdoc_finder.application.settings import SearchSettings
from localdoc_finder.application.skills.ask import AskSkill
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.application.skills.search import SearchSkill

CFG = SearchSettings(rerank=True, rerank_top_n=2, rerank_blend=1.0)


def cand(text: str, score: float) -> Candidate:
    return Candidate({"text": text, "path": text, "chunk_hash": text}, score)


class TestYesNoScore:
    def test_clear_yes_and_clear_no(self) -> None:
        assert yes_no_score([("Yes", -0.0), ("No", -6.3)]) > 0.99
        assert yes_no_score([("No", -0.0), ("Yes", -9.3)]) < 0.01

    def test_case_and_spaces_do_not_matter(self) -> None:
        assert yes_no_score([(" yes", -0.1), ("NO ", -3.0)]) == pytest.approx(
            yes_no_score([("Yes", -0.1), ("No", -3.0)])
        )

    def test_best_variant_of_a_word_wins(self) -> None:
        assert yes_no_score([("yes", -5.0), ("Yes", -0.5), ("no", -1.5)]) == pytest.approx(
            1 / (1 + math.exp(-1.0))
        )

    def test_a_missing_verdict_counts_as_the_floor(self) -> None:
        assert yes_no_score([("Yes", -0.5), ("maybe", -1.0)]) > 0.999
        assert yes_no_score([("No", -0.5)]) < 0.001
        assert LOGPROB_FLOOR < -10

    def test_neither_word_is_no_opinion(self) -> None:
        assert yes_no_score([("maybe", -1.0)]) == 0.5
        assert yes_no_score([]) == 0.5


class TestRerank:
    def test_blend_reorders_the_head_and_keeps_the_tail(self) -> None:
        found = [cand("a", 1.0), cand("b", 0.8), cand("c", 0.7)]
        out = rerank(found, [0.0, 1.0], blend=1.0)
        assert [c.row["text"] for c in out] == ["b", "a", "c"]

    def test_zero_blend_keeps_the_order(self) -> None:
        found = [cand("a", 1.0), cand("b", 0.8)]
        assert [c.row["text"] for c in rerank(found, [0.0, 1.0], blend=0.0)] == ["a", "b"]

    def test_scores_stay_on_the_fused_scale(self) -> None:
        out = rerank([cand("a", 0.5), cand("b", 0.25)], [1.0, 0.0], blend=0.5)
        assert out[0].score == pytest.approx(0.5 * (0.5 + 0.5))
        assert out[1].score == pytest.approx(0.5 * (0.5 * 0.5))

    def test_blend_mixes_both_signals(self) -> None:
        found = [cand("a", 1.0), cand("b", 0.9)]
        assert rerank(found, [0.2, 0.5], blend=0.2)[0].row["text"] == "a"
        assert rerank(found, [0.2, 0.9], blend=0.9)[0].row["text"] == "b"

    def test_zero_fused_scores_do_not_divide_by_zero(self) -> None:
        out = rerank([cand("a", 0.0), cand("b", 0.0)], [0.1, 0.9], blend=0.5)
        assert out[0].row["text"] == "b"

    def test_empty_input(self) -> None:
        assert rerank([], [], blend=0.5) == []

    def test_original_candidates_are_not_mutated(self) -> None:
        found = [cand("a", 1.0), cand("b", 0.5)]
        rerank(found, [0.0, 1.0], blend=1.0)
        assert [c.score for c in found] == [1.0, 0.5]


class TestRerankCandidates:
    def found(self) -> list[Candidate]:
        return [cand("a", 1.0), cand("b", 0.8), cand("c", 0.7)]

    def test_only_the_top_n_are_judged(self) -> None:
        fake = FakeReranker(lambda t: 1.0 if t == "b" else 0.0)
        out = rerank_candidates(fake, CFG, "q", self.found())
        assert fake.calls == [("q", ["a", "b"], False)]
        assert [c.row["text"] for c in out] == ["b", "a", "c"]

    def test_provider_error_keeps_the_order(self, caplog: pytest.LogCaptureFixture) -> None:
        fake = FakeReranker(error=ProviderError("budget"))
        found = self.found()
        assert rerank_candidates(fake, CFG, "q", found) == found
        assert "keeping the retrieval order" in caplog.text

    def test_wrong_number_of_scores_keeps_the_order(self) -> None:
        class Short:
            def score(self, query: str, texts: list[str], *, cpu: bool = False) -> list[float]:
                return [1.0]

        found = self.found()
        assert rerank_candidates(Short(), CFG, "q", found) == found  # type: ignore[arg-type]

    def test_off_or_missing_reranker_does_nothing(self) -> None:
        fake = FakeReranker()
        found = self.found()
        assert (
            rerank_candidates(fake, CFG.model_copy(update={"rerank": False}), "q", found) == found
        )
        assert rerank_candidates(None, CFG, "q", found) == found
        assert rerank_candidates(fake, CFG, "q", found[:1]) == found[:1]
        assert fake.calls == []

    def test_fake_satisfies_the_protocol(self) -> None:
        reranker: Reranker = FakeReranker()
        assert reranker.score("q", ["a"]) == [0.5]


PAYMENTS = "def retry_failed_payments(order):\n    # retry the charge with backoff\n    pass\n"
NOTES = "# Decisions\n\nWe retry failed payments with exponential backoff and a jitter.\n"


def favour_notes(text: str) -> float:
    return 1.0 if "Decisions" in text else 0.0


@pytest.fixture
def indexed(env: Env) -> None:
    for name, text in (("payments.py", PAYMENTS), ("decisions.md", NOTES)):
        (env.root / name).write_text(text, encoding="utf-8")
    env.indexer.index_paths([str(env.root / "payments.py"), str(env.root / "decisions.md")])
    env.store.maintain()


def enable(ctx: SkillContext, reranker: FakeReranker | None) -> None:
    search = ctx.settings.search.model_copy(
        update={"rerank": True, "rerank_search": True, "rerank_blend": 1.0}
    )
    ctx.settings = ctx.settings.model_copy(update={"search": search})
    if reranker is not None:
        ctx.extras[RERANKER_KEY] = reranker


class TestWiredIntoSkills:
    def test_search_uses_the_reranker(self, skill_ctx: SkillContext, indexed: None) -> None:
        plain = [r.path for r in SearchSkill(skill_ctx).search("retry failed payments")]
        fake = FakeReranker(favour_notes)
        enable(skill_ctx, fake)
        ranked = [r.path for r in SearchSkill(skill_ctx).search("retry failed payments")]
        assert fake.calls and fake.calls[0][0] == "retry failed payments"
        assert ranked[0].endswith("decisions.md")
        assert sorted(plain) == sorted(ranked)

    def test_search_skips_it_when_absent(self, skill_ctx: SkillContext, indexed: None) -> None:
        expected = [r.path for r in SearchSkill(skill_ctx).search("retry failed payments")]
        enable(skill_ctx, None)
        assert [r.path for r in SearchSkill(skill_ctx).search("retry failed payments")] == expected

    def test_search_skips_it_unless_rerank_search_is_on(
        self, skill_ctx: SkillContext, indexed: None
    ) -> None:
        fake = FakeReranker(favour_notes)
        enable(skill_ctx, fake)
        search = skill_ctx.settings.search.model_copy(update={"rerank_search": False})
        skill_ctx.settings = skill_ctx.settings.model_copy(update={"search": search})
        SearchSkill(skill_ctx).search("retry failed payments")
        assert fake.calls == []

    def test_search_skips_it_when_the_setting_is_off(
        self, skill_ctx: SkillContext, indexed: None
    ) -> None:
        fake = FakeReranker(favour_notes)
        skill_ctx.extras[RERANKER_KEY] = fake
        SearchSkill(skill_ctx).search("retry failed payments")
        assert fake.calls == []

    def test_ask_packs_sources_in_reranked_order(
        self, skill_ctx: SkillContext, indexed: None, chat: Chat
    ) -> None:
        fake = FakeReranker(favour_notes)
        enable(skill_ctx, fake)
        run = AskSkill(skill_ctx).prepare("retry failed payments")
        assert run.result.sources[0].path.endswith("decisions.md")
        assert fake.calls

    def test_ask_survives_a_failing_reranker(
        self, skill_ctx: SkillContext, indexed: None, chat: Chat
    ) -> None:
        enable(skill_ctx, FakeReranker(error=ProviderError("down")))
        assert AskSkill(skill_ctx).prepare("retry failed payments").result.sources

    def test_rerank_for_passes_the_cpu_choice(self, skill_ctx: SkillContext) -> None:
        fake = FakeReranker()
        enable(skill_ctx, fake)
        skill_ctx.state.acquire_lock(CHAT_LOCK, "someone", 60)
        rerank_for(skill_ctx, "q", [cand("a", 1.0), cand("b", 0.5)])
        assert fake.calls[0][2] is True
