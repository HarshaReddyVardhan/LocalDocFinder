from collections.abc import Iterator
from pathlib import Path

import pytest
from tests.core.conftest import Chat, CloudRig, Env, Power

from localdoc_finder.application.privacy.policy import Outbound
from localdoc_finder.application.settings import Settings
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.entrypoints.app.assistant import (
    AssistantService,
    ChatState,
    Delta,
    Failed,
    Finished,
    Step,
)

NOTES = "# Decisions\n\nWe retry failed payments with exponential backoff.\n"


def write(env: Env, rel: str, text: str) -> str:
    path = env.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.fixture
def service(skill_ctx: SkillContext, chat: Chat) -> AssistantService:
    return AssistantService(lambda: skill_ctx)


def drain(events: object) -> tuple[str, list[object]]:
    text, others = "", []
    for event in events:  # type: ignore[attr-defined]
        if isinstance(event, Delta):
            text += event.text
        elif not isinstance(event, Step):  # progress is tested on its own
            others.append(event)
    return text, others


class TestAnswersFromTheIndex:
    """Chat with nothing pinned answers from the index, as Ask did."""

    def test_streams_deltas_then_finishes_with_cited_sources_first(
        self, service: AssistantService, chat: Chat, env: Env
    ) -> None:
        env.indexer.index_paths([write(env, "decisions.md", NOTES)])
        env.store.maintain()
        chat.client.chat_reply = ["We use ", "backoff [1]."]
        text, (finished,) = drain(service.chat("how do we retry failed payments", ChatState()))
        assert text == "We use backoff [1]."
        assert isinstance(finished, Finished)
        assert finished.sources[0].n == 1
        assert "Sources:" in finished.note

    def test_errors_become_a_failed_event(
        self, service: AssistantService, chat: Chat, env: Env, power_state: Power
    ) -> None:
        env.indexer.index_paths([write(env, "decisions.md", NOTES)])
        env.store.maintain()
        power_state.on_ac = False
        _, (failed,) = drain(service.chat("retry failed payments", ChatState()))
        assert isinstance(failed, Failed)
        assert "plug in" in failed.message

    def test_nothing_indexed_is_a_not_found_answer(self, service: AssistantService) -> None:
        text, (finished,) = drain(service.chat("anything", ChatState()))
        assert "Not found" in text
        assert isinstance(finished, Finished)


class TestChat:
    def test_first_message_creates_the_session_with_pins_and_scratch(
        self, service: AssistantService, chat: Chat, env: Env
    ) -> None:
        state = ChatState(pinned=[write(env, "r.txt", "resume text")], scratch="job description")
        text, (finished,) = drain(service.chat("what is missing?", state))
        assert text == "Hello"
        assert state.session_id == finished.session_id  # type: ignore[union-attr]
        system = chat.chat_calls()[0]["messages"][0]["content"]  # type: ignore[index]
        assert "resume text" in system
        assert "job description" in system

    def test_follow_ups_reuse_the_session(self, service: AssistantService, chat: Chat) -> None:
        state = ChatState(scratch="jd")
        drain(service.chat("first", state))
        first = state.session_id
        drain(service.chat("second", state))
        assert state.session_id == first
        roles = [m["role"] for m in chat.chat_calls()[1]["messages"]]  # type: ignore[index]
        assert roles == ["system", "user", "assistant", "user"]

    def test_pinning_a_secret_fails_cleanly(self, service: AssistantService, env: Env) -> None:
        state = ChatState(pinned=[write(env, ".env", "TOKEN=1")])
        _, (failed,) = drain(service.chat("hi", state))
        assert isinstance(failed, Failed)
        assert "secret" in failed.message
        assert state.session_id is None

    def test_truncation_is_reported_in_the_final_event(
        self, service: AssistantService, env: Env
    ) -> None:
        big = write(env, "big.txt", "many words in a long document\n" * 4000)
        _, (finished,) = drain(service.chat("summarise", ChatState(pinned=[big])))
        assert "too long to read in full" in finished.note  # type: ignore[union-attr]


class TestLifecycle:
    def test_begin_prewarms_and_end_unloads(self, service: AssistantService, chat: Chat) -> None:
        service.begin_chat()
        assert service.session_active
        generate = [kw for kind, kw in chat.client.calls if kind == "generate"]
        assert generate[0]["keep_alive"] == "10m"
        service.begin_chat()  # idempotent
        service.end_chat()
        assert not service.session_active
        assert [kw["keep_alive"] for kind, kw in chat.client.calls if kind == "generate"][-1] == 0

    def test_end_and_maintain_before_anything_was_built_are_noops(
        self, skill_ctx: SkillContext
    ) -> None:
        built: list[int] = []

        def factory() -> SkillContext:
            built.append(1)
            return skill_ctx

        service = AssistantService(factory)
        service.end_chat()
        assert service.maintain() is None
        assert built == []

    def test_maintain_reports_why_the_model_was_unloaded(
        self, service: AssistantService, chat: Chat, power_state: Power
    ) -> None:
        service.begin_chat()
        power_state.on_ac = False
        assert service.maintain() == "unplugged"
        assert not service.session_active


def test_chat_state_helpers(tmp_path: Path) -> None:
    state = ChatState(session_id=3, pinned=["a", "b"], scratch="xyz")
    assert state.describe() == "2 file(s) pinned, pasted text (3 chars)"
    state.reset()
    assert (state.session_id, state.pinned, state.scratch) == (None, [], "")
    assert state.describe() == ""


class TestAnswerBetter:
    @pytest.fixture
    def local_by_default(self, cloud: CloudRig) -> CloudRig:
        cloud.router._settings = cloud.router._settings.model_copy(
            update={"routing": {"chat": "local", "code_chat": "local"}}
        )
        cloud.consent.revoke()
        return cloud

    def index(self, env: Env) -> None:
        env.indexer.index_paths(
            [
                write(env, "payments.md", NOTES + "Ticket SSN 123-45-6789 leaked.\n"),
                write(
                    env,
                    ".claude/projects/demo/memory/private.md",
                    "# Private\n\nretry failed payments secretly\n",
                ),
            ]
        )
        env.store.maintain()

    def test_not_available_without_a_cloud_provider(
        self, skill_ctx: SkillContext, chat: Chat
    ) -> None:
        service = AssistantService(lambda: skill_ctx)
        assert not service.cloud_available()
        assert service.cloud_preview_chat("q", ChatState()) is None
        assert service.cloud_preview_chat("q", ChatState()) is None
        _, (failed,) = drain(service.escalated(service.chat("q", ChatState())))
        assert isinstance(failed, Failed)
        assert "no cloud provider" in failed.message

    def test_the_preview_shows_destination_badge_masking_and_exact_text(
        self, env: Env, skill_ctx: SkillContext, local_by_default: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        assert service.cloud_available()
        preview = service.cloud_preview_chat("how do we retry failed payments", ChatState())
        assert preview is not None
        assert preview.destination == "OpenRouter / vendor/chat"
        assert preview.badge.startswith("☁ Sending 1 part of your files")
        assert "OpenRouter / vendor/chat" in preview.badge
        assert preview.shield.startswith("🛡 1 sensitive item will be masked")
        assert "[SSN REMOVED]" in preview.text
        assert "123-45-6789" not in preview.text
        assert "secretly" not in preview.text  # private files are filtered like a cloud request
        assert local_by_default.inner.sent == []  # previewing sends nothing
        assert not local_by_default.consent.granted

    def test_escalating_one_request_uses_the_cloud_then_returns_to_local(
        self, env: Env, skill_ctx: SkillContext, chat: Chat, local_by_default: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        local_by_default.inner.reply = ["Cloud answer [1]."]
        text, (finished,) = drain(
            service.escalated(service.chat("how do we retry failed payments", ChatState()))
        )
        assert text == "Cloud answer [1]."
        assert isinstance(finished, Finished)
        assert not local_by_default.consent.granted  # consent covered that one request only
        assert local_by_default.inner.sent
        assert chat.chat_calls() == []
        assert not local_by_default.router.escalate  # back to local for the next request
        drain(service.chat("how do we retry failed payments", ChatState()))
        assert chat.chat_calls()  # now handled by the local model

    def test_the_preview_is_exactly_the_text_that_is_sent(
        self, env: Env, skill_ctx: SkillContext, chat: Chat, local_by_default: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        question = "how do we retry failed payments ext:md"  # a filter the preview must honour
        preview = service.cloud_preview_chat(question, ChatState())
        assert preview is not None
        local_by_default.inner.reply = ["Cloud answer."]
        drain(service.chat_escalated(question, ChatState()))
        sent = Outbound(local_by_default.inner.sent[-1])  # exactly what reached the provider
        assert preview.text == local_by_default.privacy.preview(sent)
        assert "123-45-6789" not in preview.text

    def test_a_different_question_is_not_sent_with_an_old_preview(
        self, env: Env, skill_ctx: SkillContext, chat: Chat, local_by_default: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        service.cloud_preview_chat("how do we retry failed payments", ChatState())
        local_by_default.inner.reply = ["ok"]
        drain(service.chat_escalated("what is the refund policy", ChatState()))
        sent = Outbound(local_by_default.inner.sent[-1])  # exactly what reached the provider
        assert "refund policy" in local_by_default.privacy.preview(sent)

    def test_the_chat_preview_is_what_the_chat_turn_sends(
        self, env: Env, skill_ctx: SkillContext, chat: Chat, local_by_default: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        state = ChatState()
        preview = service.cloud_preview_chat("how do we retry failed payments", state)
        assert preview is not None
        local_by_default.inner.reply = ["Cloud answer."]
        drain(service.chat_escalated("how do we retry failed payments", state))
        sent = Outbound(local_by_default.inner.sent[-1])  # exactly what reached the provider
        assert preview.text == local_by_default.privacy.preview(sent)

    def test_escalation_resets_even_if_the_stream_fails(
        self, env: Env, skill_ctx: SkillContext, local_by_default: CloudRig
    ) -> None:
        service = AssistantService(lambda: skill_ctx)

        def boom() -> Iterator[object]:
            yield Delta("x")
            raise RuntimeError("stream died")

        with pytest.raises(RuntimeError):
            list(service.escalated(boom()))  # type: ignore[arg-type]
        assert not local_by_default.router.escalate
        assert not local_by_default.consent.granted

    def test_chat_preview_opens_the_session_and_includes_pinned_text(
        self, env: Env, skill_ctx: SkillContext, local_by_default: CloudRig
    ) -> None:
        state = ChatState(pinned=[write(env, "r.txt", "Resume of Jane\nPassport No: K1234567")])
        service = AssistantService(lambda: skill_ctx)
        preview = service.cloud_preview_chat("what is missing?", state)
        assert preview is not None
        assert state.session_id is not None
        assert "Resume of Jane" in preview.text
        assert "[PASSPORT REMOVED]" in preview.text
        assert "K1234567" not in preview.text
        assert preview.badge.startswith("☁ Sending 1 part of your files")


class TestRoutedConsent:
    """Requests the user's routing sends to the cloud, as opposed to "Answer better"."""

    @pytest.fixture
    def routed(self, cloud: CloudRig) -> CloudRig:
        cloud.consent.revoke()  # routing is "cloud" (the fixture's default), nothing agreed yet
        return cloud

    def index(self, env: Env) -> None:
        env.indexer.index_paths([write(env, "payments.md", NOTES)])
        env.store.maintain()

    def test_the_destination_names_provider_and_model(
        self, skill_ctx: SkillContext, chat: Chat, routed: CloudRig
    ) -> None:
        service = AssistantService(lambda: skill_ctx)
        assert service.cloud_destination() == "OpenRouter / vendor/chat"
        skill_ctx.extras.pop("cloud")
        assert service.cloud_destination() is None

    def test_entering_chat_leaves_the_gpu_and_the_local_model_alone(
        self, skill_ctx: SkillContext, chat: Chat, routed: CloudRig
    ) -> None:
        service = AssistantService(lambda: skill_ctx)
        service.begin_chat()
        assert not service.session_active  # no chat lock taken, the embedder keeps the GPU
        assert [kw for kind, kw in chat.client.calls if kind == "generate"] == []

    def test_the_wait_is_labelled_with_the_provider_until_the_first_word(
        self, env: Env, skill_ctx: SkillContext, chat: Chat, routed: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        question = "how do we retry failed payments"
        service.cloud_preview_chat(question, ChatState(), escalate=False)
        steps = [e.text for e in service.chat_routed(question, ChatState()) if isinstance(e, Step)]
        assert steps[-1] == "Asking OpenRouter\u2026"

    def test_the_cloud_rerank_is_off_unless_turned_on(
        self, env: Env, skill_ctx: SkillContext, chat: Chat, routed: CloudRig
    ) -> None:
        assert Settings().search.cloud_rerank is False
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        question = "how do we retry failed payments"
        service.cloud_preview_chat(question, ChatState(), escalate=False)
        drain(service.chat_routed(question, ChatState()))
        assert len(routed.inner.sent) == 1  # the answer only: no ranking request first

    def test_a_cloud_routed_request_needs_consent_until_it_is_given(
        self, env: Env, skill_ctx: SkillContext, routed: CloudRig
    ) -> None:
        service = AssistantService(lambda: skill_ctx)
        assert service.needs_cloud_consent()
        routed.consent.grant_session()
        assert not service.needs_cloud_consent()

    def test_a_local_route_needs_no_consent(
        self, skill_ctx: SkillContext, routed: CloudRig
    ) -> None:
        routed.router._settings = routed.router._settings.model_copy(
            update={"routing": {"chat": "local", "code_chat": "local"}}
        )
        assert not AssistantService(lambda: skill_ctx).needs_cloud_consent()

    def test_no_provider_needs_no_consent(self, skill_ctx: SkillContext, chat: Chat) -> None:
        assert not AssistantService(lambda: skill_ctx).needs_cloud_consent()

    def test_routed_previews_do_not_escalate_and_the_request_goes_to_the_cloud(
        self, env: Env, skill_ctx: SkillContext, chat: Chat, routed: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        question = "how do we retry failed payments"
        preview = service.cloud_preview_chat(question, ChatState(), escalate=False)
        assert preview is not None
        assert not routed.router.escalate
        routed.inner.reply = ["Cloud answer."]
        text, (finished,) = drain(service.chat_routed(question, ChatState()))
        assert text == "Cloud answer."
        assert isinstance(finished, Finished)
        assert routed.inner.sent
        assert not routed.consent.granted  # a plain yes covered that request only

    def test_remember_keeps_consent_after_the_request(
        self, env: Env, skill_ctx: SkillContext, routed: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        routed.inner.reply = ["ok"]
        drain(service.chat_routed("how do we retry failed payments", ChatState(), remember=True))
        assert routed.consent.session_granted
        assert not service.needs_cloud_consent()  # the next request goes without a dialog
        service.revoke_consent()  # hiding the popup or ending a chat keeps the user's choice
        assert routed.consent.granted

    def test_escalating_with_remember_also_keeps_it(
        self, env: Env, skill_ctx: SkillContext, routed: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        routed.inner.reply = ["ok"]
        drain(service.chat_escalated("how do we retry failed payments", ChatState(), remember=True))
        assert routed.consent.session_granted

    def test_a_chat_turn_can_be_routed_and_remembered(
        self, env: Env, skill_ctx: SkillContext, routed: CloudRig
    ) -> None:
        self.index(env)
        service = AssistantService(lambda: skill_ctx)
        state = ChatState()
        routed.inner.reply = ["Cloud chat."]
        preview = service.cloud_preview_chat(
            "how do we retry failed payments", state, escalate=False
        )
        assert preview is not None
        text, _ = drain(
            service.chat_routed("how do we retry failed payments", state, remember=True)
        )
        assert text == "Cloud chat."
        assert routed.consent.session_granted

    def test_a_failing_cloud_is_answered_locally_and_the_note_says_so(
        self, env: Env, skill_ctx: SkillContext, chat: Chat, routed: CloudRig
    ) -> None:
        from localdoc_finder.application.ports.providers import ProviderUnavailableError

        self.index(env)
        routed.consent.grant()
        routed.inner.error = ProviderUnavailableError("OpenRouter unavailable: rate limit")
        service = AssistantService(lambda: skill_ctx)
        text, (finished,) = drain(service.chat("how do we retry failed payments", ChatState()))
        assert text
        assert isinstance(finished, Finished)
        assert "OpenRouter unavailable: rate limit; answered locally with" in finished.note
        state = ChatState()
        _, events = drain(service.chat("how do we retry failed payments", state))
        done = events[-1]
        assert isinstance(done, Finished)
        assert "answered locally with" in done.note

    def test_without_remember_a_failed_stream_still_withdraws_consent(
        self, skill_ctx: SkillContext, routed: CloudRig
    ) -> None:
        service = AssistantService(lambda: skill_ctx)

        def boom() -> Iterator[object]:
            yield Delta("x")
            raise RuntimeError("stream died")

        with pytest.raises(RuntimeError):
            list(service.escalated(boom()))  # type: ignore[arg-type]
        assert not routed.consent.granted


class TestConsentLifetime:
    @pytest.fixture
    def local_by_default(self, cloud: CloudRig) -> CloudRig:
        cloud.consent.revoke()
        return cloud

    def test_ending_the_chat_revokes_consent_and_forgets_names(
        self, skill_ctx: SkillContext, chat: Chat, local_by_default: CloudRig
    ) -> None:
        service = AssistantService(lambda: skill_ctx)
        local_by_default.consent.grant()
        service.begin_chat()
        service.end_chat("closed")
        assert not local_by_default.consent.granted

    def test_hiding_revokes_consent(
        self, skill_ctx: SkillContext, local_by_default: CloudRig
    ) -> None:
        service = AssistantService(lambda: skill_ctx)
        assert service.ctx is skill_ctx  # the context is built lazily; consent lives in it
        local_by_default.consent.grant()
        service.revoke_consent()
        assert not local_by_default.consent.granted
        service.revoke_consent()  # harmless twice


class TestChatProgress:
    def test_chat_reports_searching_then_writing_before_any_text(
        self, service: AssistantService, chat: Chat, env: Env
    ) -> None:
        env.indexer.index_paths([write(env, "decisions.md", NOTES)])
        env.store.maintain()
        chat.client.chat_reply = ["backoff [1]."]
        events = list(service.chat("how do we retry failed payments", ChatState()))
        kinds = [e.text if isinstance(e, Step) else type(e).__name__ for e in events]
        assert kinds == [
            "searching your files\u2026",
            "Thinking on this PC\u2026",
            "Delta",
            "Finished",
        ]

    def test_the_app_footer_names_files_not_paths(
        self, service: AssistantService, chat: Chat, env: Env
    ) -> None:
        path = write(env, "decisions.md", NOTES)
        env.indexer.index_paths([path])
        env.store.maintain()
        chat.client.chat_reply = ["backoff [1]."]
        _, (finished,) = drain(service.chat("how do we retry failed payments", ChatState()))
        assert isinstance(finished, Finished)
        assert "- [1] decisions.md" in finished.note
        assert path not in finished.note
