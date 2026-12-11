import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from tests.core.conftest import Chat, Env, Power
from tests.core.fakes import FakeCloudInner

from localdoc_finder.application.llm.cloud import (
    CloudChatProvider,
    CloudConsent,
    CloudDestination,
    CloudRouter,
    _Restorer,
)
from localdoc_finder.application.llm.gateway import ChatBlockedError
from localdoc_finder.application.ports.providers import (
    ChatChunk,
    Message,
    ModelInfo,
    ProviderUnavailableError,
    Usage,
)
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.settings import (
    CloudProviderSettings,
    CloudSettings,
    PrivacySettings,
)

KEY_TEXT = "Passport No: K1234567 and SSN 123-45-6789"


class Clock:
    now = 1_780_000_000.0

    def __call__(self) -> float:
        return self.now


RESUME = "Jane Doe\njane@example.com\n" + KEY_TEXT + "\nBuilt systems in Python."


def make(  # type: ignore[no-untyped-def]
    env: Env,
    *,
    budget: float | None = None,
    redact: bool = False,
    consent: bool = True,
    max_output: int = 100,
    inner: FakeCloudInner | None = None,
):
    inner = inner or FakeCloudInner()
    privacy = PrivacyFilter(PrivacySettings(redact_personal=redact), env.scope)
    settings = CloudSettings(monthly_budget_usd=budget, max_output_tokens=max_output)
    gate = CloudConsent()
    if consent:
        gate.grant()
    clock = Clock()
    provider = CloudChatProvider(inner, privacy, env.state, settings, gate, clock=clock)
    return provider, inner, gate, clock


MESSAGES = [Message("system", "judge"), Message("user", f"Resume (r.pdf):\n{RESUME}")]


class TestCloudConsent:
    def test_nothing_is_granted_at_first(self) -> None:
        consent = CloudConsent()
        assert not consent.granted
        assert not consent.session_granted

    def test_a_request_grant_ends_with_the_request(self) -> None:
        consent = CloudConsent()
        consent.grant()
        assert consent.granted
        assert not consent.session_granted
        consent.revoke()
        assert not consent.granted

    def test_a_session_grant_survives_the_end_of_a_request(self) -> None:
        consent = CloudConsent()
        consent.grant()
        consent.grant_session()
        consent.revoke()
        assert consent.granted
        assert consent.session_granted

    def test_revoking_the_session_clears_everything(self) -> None:
        consent = CloudConsent()
        consent.grant()
        consent.grant_session()
        consent.revoke_session()
        assert not consent.granted
        assert not consent.session_granted

    def test_a_remembered_grant_is_restored_and_reported(self) -> None:
        changes: list[bool] = []
        consent = CloudConsent(remembered=True, on_remember_change=changes.append)
        assert consent.session_granted
        consent.grant_session()  # already remembered: nothing to store again
        consent.revoke_session()
        consent.revoke_session()
        assert changes == [False]
        consent.grant_session()
        assert changes == [False, True]

    def test_a_session_grant_lets_requests_through_the_provider(self, env: Env) -> None:
        provider, _, gate, _ = make(env, consent=False)
        gate.grant_session()
        assert "".join(c.text for c in provider.stream_chat(MESSAGES, "m"))
        gate.revoke()  # the end of a request does not undo it
        assert "".join(c.text for c in provider.stream_chat(MESSAGES, "m"))
        gate.revoke_session()
        with pytest.raises(ChatBlockedError, match="consent"):
            list(provider.stream_chat(MESSAGES, "m"))


class TestCloudChatProvider:
    def test_requests_need_consent(self, env: Env) -> None:
        provider, inner, gate, _ = make(env, consent=False)
        with pytest.raises(ChatBlockedError, match="consent"):
            list(provider.stream_chat(MESSAGES, "m"))
        assert inner.sent == []
        gate.grant()
        assert "".join(c.text for c in provider.stream_chat(MESSAGES, "m"))
        gate.revoke()
        with pytest.raises(ChatBlockedError):
            provider.chat_json(MESSAGES, "m", {})

    def test_ids_never_reach_the_cloud(self, env: Env) -> None:
        provider, inner, _, _ = make(env)
        list(provider.stream_chat(MESSAGES, "m"))
        sent = "\n".join(m.content for m in inner.sent[0])
        assert "K1234567" not in sent
        assert "123-45-6789" not in sent
        assert "[PASSPORT REMOVED]" in sent
        assert "jane@example.com" in sent  # personal details stay unless the box is ticked
        assert len(provider.prepare(MESSAGES).findings) == 2

    def test_personal_details_are_redacted_and_restored_in_the_streamed_answer(
        self, env: Env
    ) -> None:
        provider, inner, _, _ = make(env, redact=True)
        text = "".join(c.text for c in provider.stream_chat(MESSAGES, "m"))
        sent = "\n".join(m.content for m in inner.sent[0])
        assert "jane@example.com" not in sent
        assert "[EMAIL_1]" in sent
        assert text == "Contact Jane Doe at jane@example.com."  # placeholder split across chunks

    def test_json_answers_are_restored_recursively(self, env: Env) -> None:
        provider, inner, _, _ = make(env, redact=True)
        inner.json_data = {"summary": "[NAME_1] fits", "rows": [{"quote": "[EMAIL_1]"}], "n": 3}
        result = provider.chat_json(MESSAGES, "m", {})
        assert result.data == {
            "summary": "Jane Doe fits",
            "rows": [{"quote": "jane@example.com"}],
            "n": 3,
        }

    def test_usage_and_cost_are_recorded(self, env: Env) -> None:
        provider, _, _, _ = make(env)
        list(provider.stream_chat(MESSAGES, "m"))
        provider.chat_json(MESSAGES, "m", {})
        (total,) = env.state.usage_totals()
        assert (total.provider, total.model) == ("openrouter", "m")
        assert (total.prompt_tokens, total.completion_tokens) == (2000, 1000)
        assert total.cost_usd == pytest.approx(3.0)

    def test_the_monthly_budget_blocks_further_calls(self, env: Env) -> None:
        provider, inner, _, _ = make(env, budget=2.0)
        list(provider.stream_chat(MESSAGES, "m"))  # costs $1.50
        env.state.record_usage("openrouter", "m", 1, 1, 1.0)  # pushes spend over the budget
        with pytest.raises(ChatBlockedError, match="budget"):
            list(provider.stream_chat(MESSAGES, "m"))
        assert len(inner.sent) == 1

    def test_passthrough_methods(self, env: Env) -> None:
        provider, _, _, _ = make(env)
        assert provider.name == "openrouter"
        assert provider.label == "OpenRouter"
        assert [m.name for m in provider.list_models()] == ["m"]
        assert provider.capabilities("m") == {"completion"}
        assert provider.estimate_cost("m", Usage(500, 500)) == 1.0

    def test_prepare_shows_what_would_be_sent(self, env: Env) -> None:
        provider, _, _, _ = make(env)
        outbound = provider.prepare(MESSAGES)
        assert "[SSN REMOVED]" in outbound.messages[1].content


class TestRestorer:
    def test_text_without_placeholders_passes_through(self, env: Env) -> None:
        provider, _, _, _ = make(env)
        restorer = _Restorer(provider.prepare([Message("user", "hello")]))
        assert restorer.feed("a [b") == "a [b"
        assert restorer.flush() == ""

    def test_an_unterminated_bracket_is_flushed_at_the_end(self, env: Env) -> None:
        provider, _, _, _ = make(env, redact=True)
        outbound = provider.prepare([Message("user", "Jane Doe\njane@example.com")])
        restorer = _Restorer(outbound)
        assert restorer.feed("see [NAME") == "see "
        assert restorer.feed("_1] ok [x") == "Jane Doe ok "
        assert restorer.flush() == "[x"


class TestRouter:
    def setup_cloud(
        self,
        env: Env,
        chat: Chat,
        runs_locally: Callable[[str], bool] = lambda role: True,
        **overrides: Any,
    ) -> tuple[CloudRouter, CloudChatProvider, Chat]:
        inner = FakeCloudInner()
        settings = CloudSettings(
            providers={
                "openrouter": CloudProviderSettings(
                    base_url="https://openrouter.ai/api/v1",
                    label="OpenRouter",
                    models={"chat": "vendor/chat-model", "code_chat": "vendor/judge"},
                )
            },
            active="openrouter",
            **overrides,
        )
        consent = CloudConsent()
        consent.grant()
        provider = CloudChatProvider(
            inner, PrivacyFilter(PrivacySettings(), env.scope), env.state, settings, consent
        )
        router = CloudRouter(settings, provider, chat.gateway._registry, runs_locally)
        chat.gateway.router = router
        chat.gateway.runs_locally = runs_locally
        return router, provider, chat

    @pytest.mark.parametrize("policy", ["local", "auto", "cloud"])
    def test_a_role_too_big_to_run_here_always_uses_the_cloud(
        self, env: Env, chat: Chat, policy: str
    ) -> None:
        self.setup_cloud(
            env, chat, runs_locally=lambda role: role == "caption", routing={"chat": policy}
        )
        target = chat.gateway.target()
        assert (target.local, target.model, target.fallback) == (False, "vendor/chat-model", False)
        assert chat.gateway.target("caption").local  # indexing-time roles stay on the machine

    def test_too_big_with_no_cloud_says_how_to_fix_it(self, env: Env, chat: Chat) -> None:
        router = CloudRouter(CloudSettings(), None, chat.gateway._registry, lambda role: False)
        chat.gateway.router = router
        chat.gateway.runs_locally = lambda role: False
        with pytest.raises(ChatBlockedError, match="Cloud & Privacy"):
            chat.gateway.target()
        assert not chat.gateway.will_use_cloud()

    def test_reasoning_roles_default_to_an_active_cloud(self, env: Env, chat: Chat) -> None:
        self.setup_cloud(env, chat)
        target = chat.gateway.target()
        assert (target.local, target.model, target.fallback) == (False, "vendor/chat-model", True)
        assert not chat.gateway.target("code_chat").local
        assert chat.gateway.target("caption").local  # indexing-time roles stay on the machine

    def test_local_when_the_user_chose_it(self, env: Env, chat: Chat, power_state: Power) -> None:
        router, _, _ = self.setup_cloud(env, chat, routing={"chat": "local"})
        assert chat.gateway.target().local
        power_state.on_ac = False  # even on battery, "local" never goes to the cloud
        assert router("chat", chat.gateway._power) is None

    def test_default_cloud_with_no_usable_provider_stays_local(self, env: Env, chat: Chat) -> None:
        settings = CloudSettings(active="openrouter")  # active, but no key or model
        chat.gateway.router = CloudRouter(settings, None, chat.gateway._registry)
        assert chat.gateway.target().local
        chat.gateway.router = CloudRouter(CloudSettings(), None, chat.gateway._registry)
        assert chat.gateway.target().local  # no provider at all: local, as before

    def test_cloud_policy_always_uses_the_cloud(self, env: Env, chat: Chat) -> None:
        _, provider, _ = self.setup_cloud(
            env, chat, routing={"chat": "cloud", "code_chat": "cloud", "summarizer": "cloud"}
        )
        target = chat.gateway.target()
        assert (target.local, target.model, target.provider) == (
            False,
            "vendor/chat-model",
            provider,
        )
        assert chat.gateway.will_use_cloud()
        assert chat.gateway.target("code_chat").model == "vendor/judge"
        assert chat.gateway.target("summarizer").model == "vendor/chat-model"  # falls back to chat

    def test_auto_stays_local_unless_a_reason_appears(
        self, env: Env, chat: Chat, power_state: Power
    ) -> None:
        self.setup_cloud(env, chat, routing={"chat": "auto"})
        assert chat.gateway.target().local
        power_state.on_ac = False
        assert not chat.gateway.target().local  # battery: the cloud uses no local GPU
        power_state.on_ac = True
        for name in list(chat.client.models):
            if name != "qwen3-embedding:0.6b":
                del chat.client.models[name]
        chat.gateway._registry.refresh()
        assert not chat.gateway.target().local  # no local chat model fits or exists

    def test_a_routed_target_may_fall_back_but_an_escalated_one_may_not(
        self, env: Env, chat: Chat
    ) -> None:
        router, _, _ = self.setup_cloud(env, chat, routing={"chat": "cloud"})
        routed = chat.gateway.target()
        assert (routed.local, routed.fallback) == (False, True)
        with router.escalated():
            assert chat.gateway.target().fallback is False  # the user asked for the cloud

    def test_the_fallback_can_be_switched_off(self, env: Env, chat: Chat) -> None:
        self.setup_cloud(env, chat, routing={"chat": "cloud"}, fallback_to_local=False)
        assert chat.gateway.target().fallback is False

    def test_a_missing_consent_is_a_consent_error(self, env: Env) -> None:
        from localdoc_finder.application.llm.gateway import ConsentRequiredError

        provider, _, _, _ = make(env, consent=False)
        with pytest.raises(ConsentRequiredError):
            list(provider.stream_chat(MESSAGES, "m"))

    def test_answer_better_escalates_until_the_block_ends(self, env: Env, chat: Chat) -> None:
        router, _, _ = self.setup_cloud(env, chat, routing={"chat": "local"})
        with router.escalated():
            assert not chat.gateway.target().local
            with router.escalated():  # nested scopes (preview, then send) end in turn
                assert not chat.gateway.target().local
            assert not chat.gateway.target().local  # the outer scope is still open
        assert chat.gateway.target().local
        assert not router.escalate

    def test_escalation_applies_only_to_the_thread_that_asked(self, env: Env, chat: Chat) -> None:
        router, _, _ = self.setup_cloud(env, chat, routing={"chat": "local"})
        other: list[bool] = []
        with router.escalated():
            worker = threading.Thread(target=lambda: other.append(chat.gateway.target().local))
            worker.start()
            worker.join()
            assert not chat.gateway.target().local
        assert other == [True]  # e.g. an MCP call on another thread stays local

    def test_an_escalated_generator_closed_from_another_thread_ends_its_scope(
        self, env: Env, chat: Chat
    ) -> None:
        router, _, _ = self.setup_cloud(env, chat, routing={"chat": "local"})

        def answer() -> Any:
            with router.escalated():
                yield chat.gateway.target().local
                yield chat.gateway.target().local

        stream = answer()
        assert next(stream) is False
        closer = threading.Thread(target=stream.close)  # e.g. the UI cancels the stream
        closer.start()
        closer.join()
        assert not router.escalate
        assert chat.gateway.target().local

    def test_local_only_requests_bypass_the_router(self, env: Env, chat: Chat) -> None:
        self.setup_cloud(env, chat, routing={"chat": "cloud"})
        assert not chat.gateway.target().local
        assert chat.gateway.target(local_only=True).local

    def test_cloud_without_configuration_is_a_clear_error(self, env: Env, chat: Chat) -> None:
        settings = CloudSettings(routing={"chat": "cloud"})
        router = CloudRouter(settings, None, chat.gateway._registry)
        chat.gateway.router = router
        with pytest.raises(ChatBlockedError, match="no provider/model/key"):
            chat.gateway.target()
        assert not chat.gateway.will_use_cloud()
        auto = CloudRouter(CloudSettings(routing={"chat": "auto"}), None, chat.gateway._registry)
        chat.gateway.router = auto
        assert chat.gateway.target().local  # auto quietly stays local when no cloud is set up

    def test_destination_describes_where_a_request_would_go(self, env: Env, chat: Chat) -> None:
        router, _, _ = self.setup_cloud(env, chat)
        destination = router.destination("chat")
        assert destination == CloudDestination("OpenRouter", "vendor/chat-model")
        assert str(destination) == "OpenRouter / vendor/chat-model"
        assert (
            CloudRouter(CloudSettings(), None, chat.gateway._registry).destination("chat") is None
        )

    def test_an_unknown_active_provider_means_no_cloud(self, env: Env, chat: Chat) -> None:
        settings = CloudSettings(active="ghost")
        assert CloudRouter(settings, None, chat.gateway._registry).model_for("chat") is None


def test_cloud_settings_defaults_are_safe() -> None:
    settings = CloudSettings()
    assert settings.providers == {}
    assert settings.policy("chat") == "local"
    assert settings.monthly_budget_usd is None


def test_state_paths_are_not_needed(tmp_path: Path) -> None:
    assert tmp_path.exists()


class PricedInner(FakeCloudInner):
    """A provider with a price list that is only learned by listing its models."""

    def __init__(self, learnable: dict[str, float] | None = None) -> None:
        super().__init__()
        self.prices: dict[str, float] = {}  # USD per 1k tokens, in and out alike
        self.learnable = learnable or {}
        self.listed = 0
        self.options_seen: list[object] = []
        self.gate: threading.Event | None = None
        self.fail_after: int | None = None

    def has_price(self, model: str) -> bool:
        return model in self.prices

    def list_models(self) -> list[ModelInfo]:
        self.listed += 1
        self.prices.update(self.learnable)
        return super().list_models()

    def estimate_cost(self, model: str, usage: Usage) -> float:
        rate = self.prices.get(model, 0.0)
        return (usage.prompt_tokens + usage.completion_tokens) * rate / 1000.0

    def stream_chat(self, messages, model, options=None):  # type: ignore[no-untyped-def]
        self.options_seen.append(options)
        if self.gate is not None:
            self.gate.wait(5)
        for index, piece in enumerate(self.reply):
            if self.fail_after is not None and index >= self.fail_after:
                raise ProviderUnavailableError("connection dropped")
            yield ChatChunk(piece)
        yield ChatChunk("", self.usage)

    def chat_json(self, messages, model, schema, options=None):  # type: ignore[no-untyped-def]
        self.options_seen.append(options)
        if self.fail_after is not None:
            raise ProviderUnavailableError("connection dropped")
        return super().chat_json(messages, model, schema, options)


class TestBudgetAndPrices:
    def test_every_cloud_reply_is_capped_in_length(self, env: Env) -> None:
        inner = PricedInner()
        inner.prices["m"] = 0.001
        provider, _, _, _ = make(env, max_output=321, inner=inner)
        list(provider.stream_chat(MESSAGES, "m"))
        provider.chat_json(MESSAGES, "m", {})
        assert [o.max_tokens for o in inner.options_seen] == [321, 321]  # type: ignore[attr-defined]

    def test_the_price_list_is_fetched_when_a_model_has_no_price(self, env: Env) -> None:
        inner = PricedInner(learnable={"m": 0.001})
        provider, _, _, _ = make(env, budget=5.0, inner=inner)
        list(provider.stream_chat(MESSAGES, "m"))  # learns the price, then the budget applies
        assert inner.listed == 1
        (total,) = env.state.usage_totals()
        assert total.cost_usd > 0  # priced, not "$0"

    def test_an_unknown_price_with_a_budget_is_refused(self, env: Env) -> None:
        inner = PricedInner()  # lists no price for this model
        provider, _, _, _ = make(env, budget=5.0, inner=inner)
        with pytest.raises(ChatBlockedError, match="price of m is unknown"):
            list(provider.stream_chat(MESSAGES, "m"))
        assert inner.sent == []

    def test_an_unknown_price_without_a_budget_still_works(self, env: Env) -> None:
        inner = PricedInner()
        provider, _, _, _ = make(env, budget=None, inner=inner)
        assert "".join(c.text for c in provider.stream_chat(MESSAGES, "m"))

    def test_the_price_list_is_asked_for_at_most_once_an_hour(self, env: Env) -> None:
        inner = PricedInner()  # never learns anything
        provider, _, _, clock = make(env, budget=5.0, inner=inner)
        for _ in range(5):
            with pytest.raises(ChatBlockedError):
                list(provider.stream_chat(MESSAGES, "m"))
        assert inner.listed == 1
        clock.now += 3601
        with pytest.raises(ChatBlockedError):
            list(provider.stream_chat(MESSAGES, "m"))
        assert inner.listed == 2

    def test_parallel_calls_cannot_overspend_together(self, env: Env) -> None:
        inner = PricedInner()
        inner.prices["m"] = 2.0  # $2 per 1k tokens: about $0.3 worst case for each call here
        inner.gate = threading.Event()
        provider, _, _, _ = make(env, budget=0.7, max_output=100, inner=inner)
        outcomes: list[str] = []

        def call() -> None:
            try:
                list(provider.stream_chat(MESSAGES, "m"))
                outcomes.append("ok")
            except ChatBlockedError:
                outcomes.append("blocked")

        threads = [threading.Thread(target=call) for _ in range(3)]
        for thread in threads:
            thread.start()
        time.sleep(0.3)  # all three have passed through the guard (or been refused) by now
        inner.gate.set()
        for thread in threads:
            thread.join(timeout=10)
        assert outcomes.count("ok") < 3  # without the reservation, all three would have passed
        assert "blocked" in outcomes
        assert provider._reserved == 0.0  # everything reserved was given back

    def test_an_abandoned_stream_is_still_recorded_and_frees_its_reservation(
        self, env: Env
    ) -> None:
        inner = PricedInner()
        inner.prices["m"] = 0.001
        inner.reply = ["a fairly long piece of reply text " * 5, "more"]
        provider, _, _, _ = make(env, budget=5.0, inner=inner)
        stream = provider.stream_chat(MESSAGES, "m")
        next(stream)
        stream.close()  # the user closed the window mid-answer
        (total,) = env.state.usage_totals()
        assert total.completion_tokens > 0  # estimated from what was streamed
        assert provider._reserved == 0.0

    def test_a_stream_that_fails_midway_is_recorded_and_frees_its_reservation(
        self, env: Env
    ) -> None:
        inner = PricedInner()
        inner.prices["m"] = 0.001
        inner.reply = ["first part of the reply ", "second"]
        inner.fail_after = 1
        provider, _, _, _ = make(env, budget=5.0, inner=inner)
        with pytest.raises(ProviderUnavailableError):
            list(provider.stream_chat(MESSAGES, "m"))
        assert env.state.usage_totals()  # what was received is accounted for
        assert provider._reserved == 0.0

    def test_a_failed_json_call_frees_its_reservation(self, env: Env) -> None:
        inner = PricedInner()
        inner.prices["m"] = 0.001
        inner.fail_after = 0
        provider, _, _, _ = make(env, budget=5.0, inner=inner)
        with pytest.raises(ProviderUnavailableError):
            provider.chat_json(MESSAGES, "m", {})
        assert provider._reserved == 0.0


class TestFastReplies:
    def test_a_low_reasoning_effort_is_asked_for_by_default(self, env: Env) -> None:
        inner = PricedInner()
        inner.prices["m"] = 0.001
        provider, _, _, _ = make(env, inner=inner)
        list(provider.stream_chat(MESSAGES, "m"))
        assert [o.reasoning_effort for o in inner.options_seen] == ["low"]  # type: ignore[attr-defined]

    def test_turning_fast_replies_off_asks_for_nothing(self, env: Env) -> None:
        inner = PricedInner()
        inner.prices["m"] = 0.001
        settings = CloudSettings(fast_replies=False)
        provider = CloudChatProvider(
            inner,
            PrivacyFilter(PrivacySettings(), env.scope),
            env.state,
            settings,
            CloudConsent(remembered=True),
        )
        list(provider.stream_chat(MESSAGES, "m"))
        assert [o.reasoning_effort for o in inner.options_seen] == [None]  # type: ignore[attr-defined]
