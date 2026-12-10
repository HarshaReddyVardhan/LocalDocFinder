from pathlib import Path
from typing import Any

import pytest
from tests.core.conftest import Chat, CloudRig, Env

from localdoc_finder.application.llm.gateway import ChatBlockedError
from localdoc_finder.application.ports.providers import ProviderUnavailableError
from localdoc_finder.application.ports.store import sql_quote
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.skills.ask import AskInput, AskSkill
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.application.skills.chat import ChatInput, ChatSkill

# Local chosen for every reasoning role: unset routing means cloud once a provider is active.
ALL_LOCAL = {"chat": "local", "code_chat": "local"}
PUBLIC_NOTE = (
    "# Payments\n\nWe retry failed payments with backoff. Ticket SSN 123-45-6789 leaked once.\n"
)
PRIVATE_NOTE = "# Private\n\nWe also retry failed payments with a secret strategy.\n"


def write(env: Env, rel: str, text: str) -> str:
    path = env.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


def sent_text(inner: Any) -> str:
    return "\n".join(m.content for batch in inner.sent for m in batch)


@pytest.fixture
def notes(env: Env, chat: Chat, skill_ctx: SkillContext) -> dict[str, str]:
    paths = {
        "public": write(env, "payments.md", PUBLIC_NOTE),
        "private": write(env, ".claude/projects/demo/memory/payments-private.md", PRIVATE_NOTE),
    }
    env.indexer.index_paths(list(paths.values()))
    env.store.maintain()
    return paths


class TestAsk:
    def test_cloud_requests_exclude_private_files_and_say_so(
        self, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        cloud.inner.reply = ["Retries use backoff [1]."]
        run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
        list(run.deltas())
        sent = sent_text(cloud.inner)
        assert "retry failed payments with backoff" in sent
        assert "secret strategy" not in sent
        assert run.result.withheld == 1
        assert "1 private file was not sent to the cloud" in run.footer()
        assert chat.chat_calls() == []  # nothing went to the local model either

    def test_a_failing_cloud_is_answered_by_the_local_model_and_says_so(
        self, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        cloud.inner.error = ProviderUnavailableError("OpenRouter unavailable: rate limit")
        run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
        answer = "".join(run.deltas())
        assert answer  # the local model answered
        assert chat.chat_calls()
        assert run.result.notice == (
            "OpenRouter unavailable: rate limit; answered locally with qwen3.5:9b"
        )
        assert "(OpenRouter unavailable: rate limit; answered locally" in run.footer()
        assert "secret strategy" not in sent_text(cloud.inner)  # the cloud still never saw it

    def test_a_working_cloud_leaves_no_notice(
        self, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
        list(run.deltas())
        assert run.result.notice == ""

    def test_answer_better_shows_the_cloud_error_instead_of_switching_models(
        self, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        cloud.router._settings = cloud.router._settings.model_copy(update={"routing": ALL_LOCAL})
        cloud.inner.error = ProviderUnavailableError("OpenRouter unavailable: down")
        with cloud.router.escalated():
            run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
            with pytest.raises(ProviderUnavailableError):
                list(run.deltas())
        assert chat.chat_calls() == []

    def test_the_fallback_setting_turns_it_off(
        self, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        cloud.router._settings = cloud.router._settings.model_copy(
            update={"fallback_to_local": False}
        )
        cloud.inner.error = ProviderUnavailableError("OpenRouter unavailable: down")
        run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
        with pytest.raises(ProviderUnavailableError):
            list(run.deltas())
        assert chat.chat_calls() == []

    def test_a_blocked_budget_falls_back_but_a_missing_consent_does_not(
        self, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        cloud.inner.error = ChatBlockedError("the monthly cloud budget ($5.00) would be exceeded")
        run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
        list(run.deltas())
        assert "budget" in run.result.notice
        assert chat.chat_calls()
        chat.client.calls.clear()
        cloud.inner.error = None
        cloud.consent.revoke()
        run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
        with pytest.raises(ChatBlockedError, match="consent"):
            list(run.deltas())
        assert chat.chat_calls() == []

    def test_local_requests_may_use_private_files(
        self, chat: Chat, skill_ctx: SkillContext, notes: dict[str, str], cloud: CloudRig
    ) -> None:
        cloud.router._settings = cloud.router._settings.model_copy(update={"routing": ALL_LOCAL})
        result = AskSkill(skill_ctx).run(AskInput(question="how do we retry failed payments"))
        assert result.withheld == 0
        assert any("payments-private.md" in s.path for s in result.sources)
        assert cloud.inner.sent == []

    def test_ids_in_sources_are_masked_before_leaving(
        self, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        AskSkill(skill_ctx).run(AskInput(question="how do we retry failed payments"))
        sent = sent_text(cloud.inner)
        assert "123-45-6789" not in sent
        assert "[SSN REMOVED]" in sent

    def test_only_private_hits_means_not_found_and_no_cloud_call(
        self, env: Env, cloud: CloudRig, skill_ctx: SkillContext
    ) -> None:
        env.indexer.index_paths(
            [write(env, ".claude/projects/demo/memory/only.md", "# Only\n\nzebra quokka secret\n")]
        )
        env.store.maintain()
        result = AskSkill(skill_ctx).run(AskInput(question="zebra quokka"))
        assert result.not_found
        assert cloud.inner.sent == []

    def test_consent_is_required(
        self, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        cloud.consent.revoke()
        with pytest.raises(ChatBlockedError, match="consent"):
            AskSkill(skill_ctx).run(AskInput(question="how do we retry failed payments"))
        assert cloud.inner.sent == []


CODE_PUBLIC = """def retry_payment(charge):
    return backoff(charge)  # retry failed payment
"""
CODE_PRIVATE = """def retry_payment_secretly(charge):
    return vault(charge)  # retry failed payment
"""


class TestBlockedDocTypes:
    def test_a_blocked_document_type_never_reaches_the_cloud(
        self, env: Env, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext
    ) -> None:
        env.indexer.index_paths(
            [
                write(env, "retries.md", "# Retries\n\nWe retry failed payments with backoff.\n"),
                write(env, "billing.md", "# Billing\n\nWe retry failed payments invoice 4411.\n"),
            ]
        )
        env.store.maintain()
        env.store.documents.update(  # type: ignore[union-attr]
            where=f"path = {sql_quote(str(env.root / 'billing.md'))}",
            values={"doc_type": "invoice"},
        )
        skill_ctx.extras["privacy"] = PrivacyFilter(
            env.settings.privacy.model_copy(
                update={"never_send_doc_types": frozenset({"invoice"})}
            ),
            env.scope,
            env.store.doc_types_for,
        )
        cloud.inner.reply = ["Backoff [1]."]
        run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
        list(run.deltas())
        sent = sent_text(cloud.inner)
        assert "retry failed payments with backoff" in sent
        assert "invoice 4411" not in sent
        assert run.result.withheld == 1


class TestCodeRouting:
    def test_code_chat_to_the_cloud_never_carries_private_files(
        self, env: Env, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext
    ) -> None:
        # chat stays local, code_chat goes to the cloud: the privacy rule must follow the role
        # that really answers (code-heavy context), not the plain chat role.
        cloud.router._settings = cloud.router._settings.model_copy(
            update={"routing": {"chat": "local", "code_chat": "cloud"}}
        )
        skill_ctx.extras["privacy"] = PrivacyFilter(
            env.settings.privacy.model_copy(update={"never_send_globs": ("**/confidential/**",)}),
            env.scope,
        )
        env.indexer.index_paths(
            [
                write(env, "pay/retry.py", CODE_PUBLIC),
                write(env, "confidential/vault.py", CODE_PRIVATE),
            ]
        )
        env.store.maintain()
        cloud.inner.reply = ["Use backoff [1]."]
        run = AskSkill(skill_ctx).prepare("retry failed payment")
        list(run.deltas())
        assert run.result.role == "code_chat"
        sent = sent_text(cloud.inner)
        assert "backoff(charge)" in sent
        assert "vault(charge)" not in sent
        assert run.result.withheld == 1

    def test_the_route_decided_for_privacy_is_the_route_used_for_sending(
        self, env: Env, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext
    ) -> None:
        env.indexer.index_paths([write(env, "payments.md", PUBLIC_NOTE)])
        env.store.maintain()
        cloud.router._settings = cloud.router._settings.model_copy(
            update={"routing": {"chat": "local"}}
        )
        run = AskSkill(skill_ctx).prepare("how do we retry failed payments")
        # the policy flips to cloud between the privacy decision and the send
        cloud.router._settings = cloud.router._settings.model_copy(
            update={"routing": {"chat": "cloud"}}
        )
        list(run.deltas())
        assert cloud.inner.sent == []  # still went to the local model that was approved
        assert chat.chat_calls()


class TestChat:
    def test_private_files_cannot_be_pinned_in_a_cloud_chat(
        self, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        skill = ChatSkill(skill_ctx)
        session = skill.open_session("t", [notes["private"]])
        with pytest.raises(ChatBlockedError, match="private and cannot be sent"):
            skill.run(ChatInput(message="summarise", session=session))
        assert cloud.inner.sent == []

    def test_public_files_and_pasted_text_are_masked_and_sent(
        self, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        skill = ChatSkill(skill_ctx)
        skill.run(
            ChatInput(message="summarise", pin=[notes["public"]], scratch="Passport No: K1234567")
        )
        sent = sent_text(cloud.inner)
        assert "retry failed payments" in sent
        assert "K1234567" not in sent
        assert "[PASSPORT REMOVED]" in sent
        assert "123-45-6789" not in sent

    def test_the_same_pin_is_fine_for_a_local_chat(
        self, chat: Chat, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        cloud.router._settings = cloud.router._settings.model_copy(update={"routing": ALL_LOCAL})
        ChatSkill(skill_ctx).run(ChatInput(message="summarise", pin=[notes["private"]]))
        assert chat.chat_calls()
        assert cloud.inner.sent == []

    def test_retrieval_fallback_skips_private_files_in_the_cloud(
        self, cloud: CloudRig, skill_ctx: SkillContext, notes: dict[str, str]
    ) -> None:
        ChatSkill(skill_ctx).run(ChatInput(message="how do we retry failed payments"))
        sent = sent_text(cloud.inner)
        assert "retry failed payments with backoff" in sent
        assert "secret strategy" not in sent


def test_the_cloud_rig_fixture_is_available(cloud: CloudRig, tmp_path: Path) -> None:
    assert cloud.consent.granted
    assert tmp_path.exists()
