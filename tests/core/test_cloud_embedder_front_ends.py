"""Command line, doctor, worker wiring and the masking helper for the cloud embedder."""

import argparse
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.core.conftest import Env
from tests.core.providers.cloud_fakes import FakeCloudClient, make_backend
from tests.core.providers.fakes import FakeOllamaClient

from localdoc_finder.application import doctor
from localdoc_finder.application.ports.providers import ProviderError
from localdoc_finder.application.ports.store import EMBEDDER_APPROVED_KEY
from localdoc_finder.application.privacy.policy import PrivacyFilter
from localdoc_finder.application.scope import ScopePolicy
from localdoc_finder.application.settings import (
    CloudProviderSettings,
    CloudSettings,
    EmbeddingSettings,
    PrivacySettings,
    ScopeSettings,
    Settings,
)
from localdoc_finder.domain.models.hardware import Hardware
from localdoc_finder.entrypoints import cli, cli_cloud, runtime, worker
from localdoc_finder.infrastructure.providers import openai_compat
from localdoc_finder.infrastructure.providers.cloud_embed import CloudEmbedder
from localdoc_finder.infrastructure.providers.ollama import OllamaProvider
from localdoc_finder.infrastructure.secrets import MemoryKeyStore

MODEL = "text-embedding-3-small"
GPU = Hardware("RTX 2070", 8192, 7000, 32000, 16000, 8, True)


def with_openai(env: Env) -> Settings:
    cloud = CloudSettings(
        providers={
            "openai": CloudProviderSettings(base_url="https://x.invalid/v1", preset="openai")
        }
    )
    (env.data_dir / "settings.toml").write_text(
        '[cloud.providers.openai]\nbase_url = "https://x.invalid/v1"\npreset = "openai"\n',
        encoding="utf-8",
    )
    return env.settings.model_copy(update={"cloud": cloud})


@pytest.fixture
def wired(env: Env, monkeypatch: pytest.MonkeyPatch) -> Settings:
    client = FakeOllamaClient(models={"qwen3-embedding:0.6b": {"caps": ["embedding"]}})
    provider = OllamaProvider(env.settings.embedding, client=client, sleep=lambda _s: None)
    settings = with_openai(env)
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(runtime, "build_provider", lambda _s: provider)
    monkeypatch.setattr(cli, "probe_hardware", lambda: GPU)
    monkeypatch.setattr("localdoc_finder.entrypoints.runtime.probe_hardware", lambda: GPU)
    return settings


def saved(env: Env) -> dict[str, object]:
    with (env.data_dir / "settings.toml").open("rb") as handle:
        return tomllib.load(handle)["embedding"]


class TestModelsCommand:
    def test_switching_to_a_cloud_embedder_needs_yes_and_says_what_is_sent(
        self, env: Env, wired: Settings, capsys: pytest.CaptureFixture[str]
    ) -> None:
        argv = ["models", "--embedder", MODEL, "--provider", "openai"]
        assert cli.main(argv) == 2
        assert "Confirm to continue" in capsys.readouterr().err
        assert cli.main([*argv, "--yes"]) == 0
        assert "sent to openai" in capsys.readouterr().out
        assert saved(env) == {"model": MODEL, "provider": "openai"}
        assert env.state.get_meta(EMBEDDER_APPROVED_KEY) == f"openai:{MODEL}"

    def test_leaving_out_the_provider_switches_back_to_a_local_model(
        self,
        env: Env,
        wired: Settings,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert cli.main(["models", "--embedder", MODEL, "--provider", "openai", "--yes"]) == 0
        capsys.readouterr()
        on_cloud = wired.model_copy(
            update={"embedding": EmbeddingSettings(model=MODEL, provider="openai")}
        )
        monkeypatch.setattr(cli, "load_settings", lambda: on_cloud)
        assert cli.main(["models", "--embedder", "bge-m3", "--yes"]) == 0
        assert saved(env) == {"model": "bge-m3"}
        assert env.state.get_meta(EMBEDDER_APPROVED_KEY) == "bge-m3"

    def test_an_unknown_provider_is_a_usage_error(
        self, wired: Settings, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli.main(["models", "--embedder", MODEL, "--provider", "nope", "--yes"]) == 2
        assert "no cloud provider named 'nope'" in capsys.readouterr().err

    def test_provider_without_an_embedder_is_a_usage_error(
        self, wired: Settings, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli.main(["models", "--provider", "openai"]) == 2
        assert "--provider needs --embedder" in capsys.readouterr().err


class TestCloudModelsCommand:
    def parse(self, *argv: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cli_cloud.add_cloud_parsers(parser.add_subparsers(dest="command", required=True))
        return parser.parse_args(argv)

    def run(self, env: Env, preset: str, *argv: str) -> list[str]:
        cli_cloud.run_cloud(
            self.parse("cloud", "add", "p", "--preset", preset),
            env.settings,
            MemoryKeyStore(),
            lambda _t="": None,
        )
        loaded = Settings(**{**_load(env)})
        client = FakeCloudClient()
        client.model_entries = [SimpleNamespace(id="gpt-4o-mini"), SimpleNamespace(id=MODEL)]
        out: list[str] = []
        cli_cloud.run_cloud(
            self.parse("cloud", "models", "p", *argv),
            loaded,
            MemoryKeyStore({"p": "k"}),
            out.append,
            make_provider=lambda name, settings, _key: make_backend(client, preset),
        )
        return out

    def test_embeddings_flag_lists_embedding_models_with_prices(self, env: Env) -> None:
        out = self.run(env, "openai", "--embeddings")
        assert out[0].startswith("text-embedding-3-large") and "$0.02 / $0 per 1M" in out[1]
        assert out[-1] == "2 models"

    def test_the_default_listing_is_still_chat_models(self, env: Env) -> None:
        assert self.run(env, "openai")[0] == "gpt-4o-mini"

    def test_a_service_without_embeddings_says_so(self, env: Env) -> None:
        out = self.run(env, "anthropic", "--embeddings")
        assert out[0] == "p does not offer embedding models"


def _load(env: Env) -> dict[str, object]:
    from localdoc_finder.infrastructure.settings_io import load_settings

    loaded = load_settings(env.data_dir / "settings.toml")
    return {**loaded.model_dump(), "storage": env.settings.storage.model_dump()}


class TestDoctor:
    def test_a_cloud_embedder_needs_no_local_model(self, env: Env) -> None:
        settings = env.settings.model_copy(
            update={"embedding": EmbeddingSettings(model=MODEL, provider="openai")}
        )
        registry = runtime.build_model_registry(
            settings, env.state, OllamaProvider(settings.embedding, client=FakeOllamaClient())
        )
        check = doctor._embed_model_check(settings, registry)
        assert check.ok and check.detail == f"{MODEL} (cloud: openai)"


class TestWorkerWiring:
    def settings(self, env: Env, **embedding: object) -> Settings:
        cloud = CloudSettings(
            providers={"openai": CloudProviderSettings(base_url="https://x/v1", preset="openai")}
        )
        return env.settings.model_copy(
            update={"embedding": EmbeddingSettings(**embedding), "cloud": cloud}  # type: ignore[arg-type]
        )

    def build(
        self, env: Env, monkeypatch: pytest.MonkeyPatch, settings: Settings
    ) -> worker.WorkerParts:
        client = FakeCloudClient()
        monkeypatch.setattr(
            openai_compat, "OpenAICompatibleProvider", lambda *_a: make_backend(client)
        )
        monkeypatch.setattr(runtime, "KeyringStore", lambda: MemoryKeyStore({"openai": "sk-key"}))
        monkeypatch.setattr(
            runtime,
            "build_provider",
            lambda s: OllamaProvider(s.embedding, client=FakeOllamaClient()),
        )
        monkeypatch.setattr(runtime, "open_store", lambda *_a: env.store)
        monkeypatch.setattr(runtime, "load_prototypes", lambda *_a: {})
        monkeypatch.setattr(runtime, "build_scope", lambda _s: env.scope)
        monkeypatch.setattr(runtime, "build_projects", lambda *_a: env.projects)
        return worker.build_parts(settings, env.state, worker.build_gate(settings, env.state))

    def test_a_local_embedder_has_no_never_send_filter(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        parts = self.build(env, monkeypatch, self.settings(env))
        assert isinstance(parts.embedder, OllamaProvider) and parts.withhold is None

    def test_a_cloud_embedder_brings_the_never_send_filter(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = self.settings(env, model=MODEL, provider="openai")
        parts = self.build(env, monkeypatch, settings)
        assert isinstance(parts.embedder, CloudEmbedder)
        assert parts.withhold is not None
        assert parts.withhold(str(Path.home() / "proj" / ".env"), None)  # a secret file
        assert not parts.withhold(str(Path.home() / "docs" / "a.md"), "other")
        assert parts.unload == parts.embedder.unload_embedder

    def test_the_reindex_approval_names_provider_and_model(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[str | None] = []

        def fake_build(_s: object, state: object, _g: object) -> worker.WorkerParts:
            seen.append(state.get_meta(EMBEDDER_APPROVED_KEY))  # type: ignore[attr-defined]
            raise ProviderError("stop here")

        settings = self.settings(env, model=MODEL, provider="openai")
        monkeypatch.setattr(worker, "load_settings", lambda: settings)
        monkeypatch.setattr(worker, "configure_logging", lambda *_a, **_k: None)
        monkeypatch.setattr(worker, "build_parts", fake_build)
        monkeypatch.setattr(worker, "ensure_ollama_running", lambda _h: None)
        monkeypatch.setattr(worker, "build_gate", lambda *_a: _OpenGate())
        assert worker.main(["--model", "mistral-embed", "--reindex"]) == worker.EXIT_PROVIDER
        assert seen == ["openai:mistral-embed"]

    def test_ollama_is_not_started_for_a_cloud_only_run(
        self, env: Env, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started: list[str] = []
        monkeypatch.setattr(worker, "ensure_ollama_running", started.append)
        monkeypatch.setattr(worker, "build_gate", lambda *_a: _OpenGate())

        def fail(*_a: object) -> worker.WorkerParts:
            raise ProviderError("stop")

        monkeypatch.setattr(worker, "build_parts", fail)
        cloud = self.settings(env, model=MODEL, provider="openai")
        worker._run(cloud, env.state, argparse.Namespace(allow_battery=False))
        assert started == []
        worker._run(self.settings(env), env.state, argparse.Namespace(allow_battery=False))
        assert len(started) == 1


class _OpenGate:
    def worker_may_continue(
        self, allow_battery: bool = False, respect_activity: bool = True
    ) -> tuple[bool, str]:
        return True, ""


class TestMaskForEmbedding:
    def filter(self, **kw: object) -> PrivacyFilter:
        return PrivacyFilter(PrivacySettings(**kw), ScopePolicy(ScopeSettings()))  # type: ignore[arg-type]

    TEXT = "Jane Doe\njane.doe@example.com\nPassport No: K1234567\nSSN: 123-45-6789\nPython."

    def test_ids_are_always_masked(self) -> None:
        masked = self.filter().mask_for_embedding(self.TEXT)
        assert "123-45-6789" not in masked and "K1234567" not in masked
        assert "Python." in masked and "jane.doe@example.com" in masked

    def test_personal_details_too_when_the_option_is_on(self) -> None:
        masked = self.filter(redact_personal=True).mask_for_embedding(self.TEXT)
        assert "jane.doe@example.com" not in masked and "123-45-6789" not in masked

    def test_one_text_gives_one_result_whatever_was_masked_before(self) -> None:
        f = self.filter(redact_personal=True)
        first = f.mask_for_embedding(self.TEXT)
        f.mask_for_embedding("Name: Someone Else\nsomeone@else.org")
        f.prepare([])  # chat requests learn names; the embedding mask must not use them
        assert f.mask_for_embedding(self.TEXT) == first

    def test_it_matches_what_a_chat_request_would_send(self) -> None:
        from localdoc_finder.application.ports.providers import Message

        f = self.filter()
        chat = f.prepare([Message("user", self.TEXT)]).messages[0].content
        assert f.mask_for_embedding(self.TEXT) == chat
