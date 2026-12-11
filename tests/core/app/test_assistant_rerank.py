"""The cloud rerank in the GUI: the passages it sends are shown to the user first, and it runs
after the user has agreed, not before (retrieval happens before the consent is asked)."""

import re

import pytest
from tests.core.conftest import Chat, CloudRig, Env
from tests.core.test_cloud_rerank import (  # noqa: F401  (indexed is a fixture)
    QUERY,
    favour,
    indexed,
    is_rerank,
    passages_of,
    rerank_requests,
    use_cloud_rerank,
)

from localdoc_finder.application.skills.ask import AskSkill
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.entrypoints.app.assistant import (
    AssistantService,
    ChatState,
    Delta,
    Failed,
    Finished,
    Step,
)

RANKED_NOTE = re.compile(r"\(used the best (\d+) of (\d+) matches\)")


def drain(events: object) -> tuple[str, list[object]]:
    text, others = "", []
    for event in events:  # type: ignore[attr-defined]
        if isinstance(event, Delta):
            text += event.text
        elif not isinstance(event, Step):  # progress is tested on its own
            others.append(event)
    return text, others


@pytest.fixture
def routed(skill_ctx: SkillContext, cloud: CloudRig, indexed: dict[str, str]) -> CloudRig:  # noqa: F811
    """Routing sends Ask and Chat to the cloud, the user has not agreed yet, rerank on."""
    use_cloud_rerank(skill_ctx)
    cloud.consent.revoke()
    return cloud


@pytest.fixture
def service(skill_ctx: SkillContext, chat: Chat) -> AssistantService:
    return AssistantService(lambda: skill_ctx)


def body_of(passage: str) -> str:
    """A stored chunk starts with a ``project > path > symbol`` line; the preview lists the path
    and symbol in each source's heading and shows the rest verbatim."""
    return passage.split("\n", 1)[1]


def plain_order(ctx: SkillContext) -> list[str]:
    """The retrieval order, with the cloud rerank off."""
    use_cloud_rerank(ctx, on=False)
    try:
        return [s.path for s in AskSkill(ctx).prepare(QUERY).result.sources]
    finally:
        use_cloud_rerank(ctx)


def answer_requests(rig: CloudRig) -> list[list[object]]:
    return [m for m in rig.inner.sent if not is_rerank(m)]  # type: ignore[misc]


class TestAskPerRequestConsent:
    def test_the_preview_lists_the_rerank_set_and_says_what_happens(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        preview = service.cloud_preview_chat(QUERY, ChatState(), escalate=False)
        assert preview is not None
        assert preview.ranking.startswith("Before answering, the cloud model first picks ")
        assert preview.ranking.endswith(" matches.")
        assert "retry_failed_payments" in preview.text
        assert "exponential backoff" in preview.text
        assert routed.inner.sent == []  # previewing sends nothing, the rerank included

    def test_the_rerank_runs_after_consent_before_the_answer_with_the_previewed_passages(
        self, service: AssistantService, routed: CloudRig, skill_ctx: SkillContext
    ) -> None:
        plain = plain_order(skill_ctx)
        loser = "retry_failed_payments" if plain[0].endswith("decisions.md") else "Decisions"
        routed.inner.json_fn = favour(loser)
        routed.inner.reply = ["Cloud answer."]
        preview = service.cloud_preview_chat(QUERY, ChatState(), escalate=False)
        assert preview is not None
        text, (finished,) = drain(service.chat_routed(QUERY, ChatState()))
        rerank, answer = routed.inner.sent
        assert is_rerank(rerank)
        assert not is_rerank(answer)
        assert text == "Cloud answer."
        assert isinstance(finished, Finished)
        for passage in passages_of(rerank):
            assert body_of(passage) in preview.text  # what was previewed, nothing else
        for source in finished.sources:
            assert source.text in preview.text
        assert finished.sources[0].path != plain[0]  # the cloud's ranking decided the order
        assert not routed.consent.granted

    def test_the_note_after_the_answer_counts_the_rerank_call(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        routed.inner.json_fn = favour("Decisions")
        service.cloud_preview_chat(QUERY, ChatState(), escalate=False)
        _, (finished,) = drain(service.chat_routed(QUERY, ChatState()))
        assert isinstance(finished, Finished)
        match = RANKED_NOTE.search(finished.note)
        assert match is not None
        assert int(match.group(2)) == len(passages_of(routed.inner.sent[0]))
        assert int(match.group(1)) == len(finished.sources)

    def test_the_answer_uses_only_what_was_previewed_not_a_new_retrieval(
        self, env: Env, service: AssistantService, routed: CloudRig
    ) -> None:
        service.cloud_preview_chat(QUERY, ChatState(), escalate=False)
        newer = env.root / "newer.md"
        newer.write_text("# Newer\n\nretry failed payments NEWER-MARKER\n", encoding="utf-8")
        env.indexer.index_paths([str(newer)])
        env.store.maintain()
        drain(service.chat_routed(QUERY, ChatState()))
        sent = "\n".join(m.content for batch in routed.inner.sent for m in batch)
        assert "NEWER-MARKER" not in sent

    def test_private_files_are_in_neither_the_preview_nor_any_request(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        preview = service.cloud_preview_chat(QUERY, ChatState(), escalate=False)
        assert preview is not None
        drain(service.chat_routed(QUERY, ChatState()))
        sent = "\n".join(m.content for batch in routed.inner.sent for m in batch)
        assert "secret strategy" not in preview.text
        assert "secret strategy" not in sent

    def test_a_failing_rerank_after_consent_keeps_the_retrieval_order(
        self, service: AssistantService, routed: CloudRig, skill_ctx: SkillContext
    ) -> None:
        plain = plain_order(skill_ctx)
        routed.inner.json_data = "not scores"
        service.cloud_preview_chat(QUERY, ChatState(), escalate=False)
        _, (finished,) = drain(service.chat_routed(QUERY, ChatState()))
        assert isinstance(finished, Finished)
        assert len(rerank_requests(routed)) == 1
        assert len(answer_requests(routed)) == 1  # the answer is still written
        assert [s.path for s in finished.sources] == plain

    def test_without_the_preview_the_rerank_still_waits_for_the_consent(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        routed.inner.json_fn = favour("Decisions")
        drain(
            service.chat_routed(QUERY, ChatState())
        )  # prepared at send time, after the consent is granted
        assert is_rerank(routed.inner.sent[0])
        assert len(routed.inner.sent) == 2

    def test_a_declined_preview_sends_nothing(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        service.cloud_preview_chat(
            QUERY, ChatState(), escalate=False
        )  # the user presses Cancel: nothing follows
        assert routed.inner.sent == []
        assert not routed.consent.granted


class TestAskAlreadyConsented:
    def test_session_consent_reranks_while_preparing_as_before(
        self, routed: CloudRig, skill_ctx: SkillContext
    ) -> None:
        routed.consent.grant_session()
        routed.inner.json_fn = favour("Decisions")
        run = AskSkill(skill_ctx).prepare(QUERY)
        assert len(rerank_requests(routed)) == 1  # during prepare: nothing waits for a yes
        assert run.ranking_line == ""
        assert run.result.ranked >= 2

    def test_the_note_counts_the_rerank_there_too(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        routed.consent.grant_session()
        routed.inner.json_fn = favour("Decisions")
        _, (finished,) = drain(service.chat_routed(QUERY, ChatState()))
        assert isinstance(finished, Finished)
        assert RANKED_NOTE.search(finished.note) is not None

    def test_the_preview_has_no_ranking_line_when_nothing_waits(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        routed.consent.grant_session()
        preview = service.cloud_preview_chat(QUERY, ChatState(), escalate=False)
        assert preview is not None
        assert preview.ranking == ""


class TestChatPerRequestConsent:
    def test_the_preview_lists_the_rerank_set_then_the_rerank_runs_after_consent(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        routed.inner.json_fn = favour("Decisions")
        routed.inner.reply = ["Cloud chat."]
        state = ChatState()
        preview = service.cloud_preview_chat(QUERY, state, escalate=False)
        assert preview is not None
        assert preview.ranking.startswith("Before answering, the cloud model first picks ")
        assert routed.inner.sent == []
        text, (finished,) = drain(service.chat_routed(QUERY, state))
        rerank, answer = routed.inner.sent
        assert is_rerank(rerank)
        assert not is_rerank(answer)
        assert text == "Cloud chat."
        assert isinstance(finished, Finished)
        for passage in passages_of(rerank):
            assert body_of(passage) in preview.text
        sources = answer[-1].content  # type: ignore[attr-defined]  # numbered, as in Ask
        assert "secret strategy" not in sources
        assert sources.index("Decisions") < sources.index("retry_failed_payments")  # ranked first
        assert RANKED_NOTE.search(finished.note) is not None

    def test_each_follow_up_turn_is_previewed_and_reranked_again(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        routed.inner.json_fn = favour("Decisions")
        state = ChatState()
        for turn in (1, 2):
            preview = service.cloud_preview_chat(QUERY, state, escalate=False)
            assert preview is not None
            assert preview.ranking
            assert len(rerank_requests(routed)) == turn - 1  # the preview itself sends nothing
            _, events = drain(service.chat_routed(QUERY, state))
            assert not any(isinstance(e, Failed) for e in events)
            assert len(rerank_requests(routed)) == turn
            assert not routed.consent.granted  # a plain yes covered that turn only

    def test_a_failing_rerank_keeps_the_order_and_the_turn(
        self, service: AssistantService, routed: CloudRig
    ) -> None:
        routed.inner.json_data = "not scores"
        state = ChatState()
        service.cloud_preview_chat(QUERY, state, escalate=False)
        text, (finished,) = drain(service.chat_routed(QUERY, state))
        assert isinstance(finished, Finished)
        assert len(rerank_requests(routed)) == 1
        assert len(answer_requests(routed)) == 1
        assert text


def test_ranking_step_comes_before_the_cloud_rerank_runs(
    service: AssistantService, routed: CloudRig
) -> None:
    service.cloud_preview_chat(QUERY, ChatState(), escalate=False)
    seen: list[tuple[str, int]] = []
    for event in service.chat_routed(QUERY, ChatState()):
        if isinstance(event, Step):
            seen.append((event.text, len(routed.inner.sent)))
    texts = [text for text, _ in seen]
    assert texts[0].startswith("Picking the best of ") and texts[0].endswith(" matches\u2026")
    assert seen[0][1] == 0  # nothing had been sent when the step was shown
    assert texts[-1] == "Asking OpenRouter\u2026"
    assert seen[-1][1] == 1  # the rerank was done by then
