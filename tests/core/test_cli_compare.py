from pathlib import Path

import pytest
from tests.core.conftest import Chat, CloudRig, Env

from localdoc_finder import cli
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.settings import PrivacySettings
from localdoc_finder.application.skills.base import SkillContext
from localdoc_finder.entrypoints import runtime

OFFER_A = "Offer A: salary 90000 EUR, 25 days holiday."
OFFER_B = "Offer B: salary 85000 EUR, 30 days holiday."


@pytest.fixture
def wired(env: Env, skill_ctx: SkillContext, monkeypatch: pytest.MonkeyPatch) -> SkillContext:
    monkeypatch.setattr(cli, "load_settings", lambda: env.settings)
    monkeypatch.setattr(runtime, "build_skill_context", lambda _s, _st: skill_ctx)
    return skill_ctx


def write(env: Env, name: str, text: str) -> str:
    path = env.root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_compare_streams_the_answer_and_lists_its_sources(
    env: Env, wired: SkillContext, chat: Chat, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = write(env, "offer_a.txt", OFFER_A), write(env, "offer_b.txt", OFFER_B)
    chat.client.chat_reply = ["B has more holiday ", "[offer_b.txt]."]
    assert cli.main(["compare", "-p", "Which offer is better?", a, b]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("B has more holiday [offer_b.txt].")
    assert f"- [offer_b.txt] {b}" in captured.out
    system = chat.chat_calls()[0]["messages"][0]["content"]  # type: ignore[index]
    assert "=== [offer_a.txt] ===" in system


def test_pasted_texts_are_added_with_their_labels(
    env: Env, wired: SkillContext, chat: Chat, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write(env, "offer_a.txt", OFFER_A)
    code = cli.main(
        ["compare", "-p", "differences", a, "--text", "Email=Offer B pays 85000 = less"]
    )
    assert code == 0
    system = chat.chat_calls()[0]["messages"][0]["content"]  # type: ignore[index]
    assert "=== [Email] ===" in system
    assert "Offer B pays 85000 = less" in system  # only the first = splits label from text


def test_an_unlabelled_text_is_rejected_with_a_hint(
    env: Env, wired: SkillContext, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write(env, "offer_a.txt", OFFER_A)
    assert cli.main(["compare", "-p", "x", a, "--text", "no separator"]) == cli.EXIT_USAGE
    assert "LABEL=TEXT" in capsys.readouterr().err


def test_fewer_than_two_documents_is_a_usage_error(
    env: Env, wired: SkillContext, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write(env, "offer_a.txt", OFFER_A)
    assert cli.main(["compare", "-p", "x", a]) == cli.EXIT_USAGE
    assert "at least 2" in capsys.readouterr().err


def test_a_missing_file_and_a_blank_instruction_are_usage_errors(
    env: Env, wired: SkillContext, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = write(env, "offer_a.txt", OFFER_A), write(env, "offer_b.txt", OFFER_B)
    assert cli.main(["compare", "-p", "x", a, str(env.root / "gone.txt")]) == cli.EXIT_USAGE
    assert "does not exist" in capsys.readouterr().err
    assert cli.main(["compare", "-p", "  ", a, b]) == cli.EXIT_USAGE
    assert "what you want" in capsys.readouterr().err


def test_the_instruction_is_required(env: Env, wired: SkillContext) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(["compare", "a.txt", "b.txt"])
    assert stop.value.code == cli.EXIT_USAGE


def test_unreadable_files_exit_1_naming_the_file(
    env: Env, wired: SkillContext, chat: Chat, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = write(env, ".env", "TOKEN=1")
    b = write(env, "b.txt", OFFER_B)
    assert cli.main(["compare", "-p", "x", secret, b]) == cli.EXIT_ERROR
    assert "secret" in capsys.readouterr().err
    assert chat.chat_calls() == []


def test_the_cloud_needs_consent_on_the_command_line(
    env: Env,
    wired: SkillContext,
    chat: Chat,
    cloud: CloudRig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud.consent.revoke()
    a, b = write(env, "a.txt", OFFER_A), write(env, "b.txt", OFFER_B)
    assert cli.main(["compare", "-p", "x", a, b]) == cli.EXIT_ERROR
    assert "--cloud-ok" in capsys.readouterr().err
    assert cloud.inner.sent == []
    assert chat.chat_calls() == []  # never answered locally instead


@pytest.mark.parametrize("position", ["before", "after"])
def test_cloud_ok_grants_consent_wherever_it_is_given(
    position: str, env: Env, wired: SkillContext, chat: Chat, cloud: CloudRig
) -> None:
    cloud.consent.revoke()
    a, b = write(env, "a.txt", OFFER_A), write(env, "b.txt", OFFER_B)
    cloud.inner.reply = ["ok [a.txt]"]
    command = ["compare", "-p", "x", a, b]
    argv = ["--cloud-ok", *command] if position == "before" else [*command, "--cloud-ok"]
    assert cli.main(argv) == 0
    assert len(cloud.inner.sent) == 1


def test_never_send_files_are_refused_for_the_cloud(
    env: Env,
    wired: SkillContext,
    chat: Chat,
    cloud: CloudRig,
    capsys: pytest.CaptureFixture[str],
) -> None:
    private = write(env, "private/diary.txt", "my private life")
    b = write(env, "b.txt", OFFER_B)
    wired.extras["privacy"] = PrivacyFilter(
        PrivacySettings(never_send_globs=("**/private/**",)), env.scope
    )
    assert cli.main(["--cloud-ok", "compare", "-p", "x", private, b]) == cli.EXIT_ERROR
    assert "diary.txt is private" in capsys.readouterr().err
    assert cloud.inner.sent == []


def test_compare_is_not_generated_twice(wired: SkillContext) -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["compare", "-p", "x", "a", "b"])
    assert args.command == "compare" and not hasattr(args, "skill")
    assert Path("a").name == "a"
