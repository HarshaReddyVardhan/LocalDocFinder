"""The search embedder's provider setting and the index identity derived from it."""

import os
from pathlib import Path

import pytest

from localdoc_finder.application import settings as s
from localdoc_finder.infrastructure import settings_io


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    for key in [k for k in os.environ if k.startswith("LDF_")]:
        monkeypatch.delenv(key)


def write_toml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "settings.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_embedding_is_local_by_default_and_its_identity_is_the_plain_model_name() -> None:
    cfg = s.Settings().embedding
    assert cfg.provider is None and not cfg.is_cloud
    assert cfg.identity == cfg.model  # an index built before cloud embedders stays valid


def test_a_cloud_embedder_identity_is_provider_qualified() -> None:
    assert s.embedding_identity("openai", "text-embedding-3-small") == (
        "openai:text-embedding-3-small"
    )
    assert s.embedding_identity(None, "nomic-embed-text") == "nomic-embed-text"
    cfg = s.EmbeddingSettings(model="text-embedding-3-small", provider="openai")
    assert cfg.is_cloud and cfg.identity == "openai:text-embedding-3-small"


def test_the_same_model_name_at_two_providers_has_two_identities() -> None:
    assert s.embedding_identity("a", "m") != s.embedding_identity("b", "m")


def test_embedding_provider_must_be_a_configured_cloud_provider(tmp_path: Path) -> None:
    path = write_toml(
        tmp_path, '[embedding]\nprovider = "openai"\nmodel = "text-embedding-3-small"\n'
    )
    with pytest.raises(s.SettingsError, match=r"embedding\.provider is 'openai'"):
        settings_io.load_settings(path)


def test_embedding_provider_is_accepted_when_configured(tmp_path: Path) -> None:
    path = write_toml(
        tmp_path,
        '[embedding]\nprovider = "openai"\nmodel = "text-embedding-3-small"\n'
        '[cloud.providers.openai]\nbase_url = "https://api.openai.com/v1"\n',
    )
    assert settings_io.load_settings(path).embedding.identity == "openai:text-embedding-3-small"


def test_a_blank_embedding_provider_means_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LDF_EMBEDDING__PROVIDER", "")
    assert settings_io.load_settings(tmp_path / "nope.toml").embedding.provider is None
