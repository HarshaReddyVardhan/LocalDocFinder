"""Search in the cloud: no embedder memory, no local embedder in the Models tab, switchable."""

import tomllib
from pathlib import Path

import pytest
from tests.core.providers.fakes import FakeOllamaClient

from localdoc_finder.application.models.manager import ModelChangeError, ModelManager
from localdoc_finder.application.models.registry import ModelRegistry
from localdoc_finder.application.ports.store import EMBEDDER_APPROVED_KEY
from localdoc_finder.application.settings import EmbeddingSettings
from localdoc_finder.domain.models.catalog import ROLE_EMBED, load_catalog
from localdoc_finder.domain.models.hardware import Hardware
from localdoc_finder.domain.models.residency import (
    MIN_FREE_BESIDE_MODELS_MB,
    Placement,
    PlacementChoice,
    local_chat_fits,
    plan_memory,
)
from localdoc_finder.infrastructure.providers.ollama import OllamaProvider
from localdoc_finder.infrastructure.settings_io import FileSettingsWriter, load_settings
from localdoc_finder.infrastructure.store.sqlite import StateDb

GPU = Hardware("RTX 2070", 8192, 7000, 32000, 16000, 8, True)
LOCAL = "qwen3-embedding:0.6b"
CLOUD_MODEL = "text-embedding-3-small"
SETTINGS = (
    '[cloud.providers.openai]\nbase_url = "https://api.openai.com/v1"\npreset = "openai"\n'
    '[cloud.providers.mistral]\nbase_url = "https://api.mistral.ai/v1"\npreset = "mistral"\n'
)


class TestResidencyWithACloudEmbedder:
    def test_the_embedder_holds_no_memory_so_a_bigger_chat_model_fits(self) -> None:
        chat = GPU.vram_total_mb - MIN_FREE_BESIDE_MODELS_MB
        assert not local_chat_fits(GPU, 600, chat)
        assert local_chat_fits(GPU, 0, chat)

    def test_nothing_swaps_whatever_the_chat_model_size(self) -> None:
        plan = plan_memory(GPU, 0, 20_000, embed_cloud=True)
        assert plan.placement is Placement.BOTH_LOADED
        assert plan.advice() == ()

    def test_the_users_swap_choice_does_not_apply_to_a_cloud_embedder(self) -> None:
        plan = plan_memory(GPU, 0, 4000, choice=PlacementChoice.SWAP, embed_cloud=True)
        assert plan.placement is Placement.BOTH_LOADED

    def test_the_summary_does_not_talk_about_an_embedder_sharing_the_gpu(self) -> None:
        summary = plan_memory(GPU, 0, 4000, embed_cloud=True).summary()
        assert "Search runs in the cloud" in summary
        assert "embedder" not in summary.lower() and "swap:" not in summary
        both = plan_memory(GPU, 0, None, chat_local=False, embed_cloud=True).summary()
        assert both == "Search and chat run in the cloud; no model is loaded on this PC."

    def test_a_local_embedder_still_swaps_when_it_must(self) -> None:
        plan = plan_memory(GPU, 600, 20_000)
        assert plan.placement is Placement.SWAP and "embedder" in plan.summary()


class World:
    def __init__(self, tmp_path: Path, *, provider: str | None = None, model: str = LOCAL) -> None:
        self.client = FakeOllamaClient(
            models={
                LOCAL: {"caps": ["embedding"], "size": 600 * 1024**2},
                "qwen3.5:9b": {"caps": ["completion"], "size": 6 * 1024**3},
            }
        )
        self.provider = OllamaProvider(EmbeddingSettings(), client=self.client)
        self.state = StateDb(tmp_path / "data")
        self.path = tmp_path / "data" / "settings.toml"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(SETTINGS, encoding="utf-8")
        self.registry = ModelRegistry(
            load_catalog(),
            [self.provider],
            self.state,
            hardware_probe=lambda: GPU,
            pinned_embed=model,
            embed_provider=provider,
        )
        self.registry.refresh()
        self.manager = ModelManager(
            self.registry,
            self.provider,
            self.state,
            self.path,
            indexed_files=lambda: 800,
            settings_writer=FileSettingsWriter(),
            cloud_providers=lambda: ["openai", "mistral"],
        )

    def saved(self) -> dict[str, object]:
        with self.path.open("rb") as handle:
            return tomllib.load(handle)["embedding"]


@pytest.fixture
def local(tmp_path: Path) -> World:
    return World(tmp_path)


@pytest.fixture
def cloud(tmp_path: Path) -> World:
    return World(tmp_path, provider="openai", model=CLOUD_MODEL)


class TestRegistry:
    def test_it_says_which_provider_runs_search(self, local: World, cloud: World) -> None:
        assert local.registry.embed_provider is None
        assert local.registry.embed_identity == LOCAL
        assert cloud.registry.embed_provider == "openai"
        assert cloud.registry.embed_identity == f"openai:{CLOUD_MODEL}"

    def test_the_embed_role_is_not_resolved_against_installed_ollama_models(
        self, cloud: World
    ) -> None:
        resolution = cloud.registry.resolve(ROLE_EMBED, GPU)
        assert resolution.model == CLOUD_MODEL and resolution.reason == "cloud: openai"

    def test_a_same_named_local_model_is_not_mistaken_for_the_cloud_one(
        self, tmp_path: Path
    ) -> None:
        world = World(tmp_path, provider="openai", model=LOCAL)  # a cloud model named like a local
        assert world.registry.resolve(ROLE_EMBED, GPU).reason == "cloud: openai"
        assert world.registry.memory_plan(hardware=GPU).embed_mb == 0
        report = world.registry.report(GPU)
        assert ROLE_EMBED not in {r for row in report.rows for r in row.roles}

    def test_no_local_embedder_is_recommended(self, cloud: World, local: World) -> None:
        assert all(r.role != ROLE_EMBED for r in cloud.registry.report(GPU).recommendations)

    def test_memory_plan_and_runs_locally_count_the_embedder_as_zero(
        self, cloud: World, local: World
    ) -> None:
        plan = cloud.registry.memory_plan(hardware=GPU)
        assert plan.embed_mb == 0 and plan.embed_cloud and plan.placement is Placement.BOTH_LOADED
        assert "embedder" not in plan.summary().lower()
        beside = local.registry.memory_plan(hardware=GPU)
        assert beside.embed_mb and beside.placement is Placement.SWAP  # the same chat model swaps
        assert not local.registry.runs_locally("chat", GPU)
        assert not cloud.registry.runs_locally("chat", GPU)  # 6.6 GB + 3 GB spare: too big anyway
        small = Hardware("RTX 4070", 12288, 11000, 32000, 16000, 8, True)
        assert cloud.registry.runs_locally("chat", small) and local.registry.runs_locally(
            "chat", small
        )  # room for both
        tight = Hardware("RTX 3060", 10240, 9000, 32000, 16000, 8, True)  # 10 GB: 6.6 + 3 + 1.2
        assert cloud.registry.runs_locally("chat", tight)  # only fits without the local embedder
        assert not local.registry.runs_locally("chat", tight)

    def test_no_reindex_notice_for_the_embedder_already_in_use(
        self, cloud: World, local: World
    ) -> None:
        assert cloud.registry.reindex_notice(CLOUD_MODEL, 10, "openai") is None
        assert local.registry.reindex_notice(LOCAL, 10) is None
        assert cloud.registry.reindex_notice(CLOUD_MODEL, 10, "mistral") is not None
        assert cloud.registry.reindex_notice(CLOUD_MODEL, 10) is not None  # the cloud name, local

    def test_the_notice_for_a_cloud_embedder_says_what_is_sent(self, local: World) -> None:
        notice = local.registry.reindex_notice(CLOUD_MODEL, 100, "openai")
        assert notice is not None
        assert "cloud: openai" in notice.message and "sent to openai" in notice.message
        plain = local.registry.reindex_notice("bge-m3", 100)
        assert plain is not None and "sent to" not in plain.message


class TestSwitching:
    def test_local_to_cloud_writes_both_settings_and_approves_the_new_identity(
        self, local: World
    ) -> None:
        notice = local.manager.change_embedder(CLOUD_MODEL, confirmed=True, provider="openai")
        assert notice is not None and "openai" in notice.message
        assert local.saved() == {"model": CLOUD_MODEL, "provider": "openai"}
        assert local.state.get_meta(EMBEDDER_APPROVED_KEY) == f"openai:{CLOUD_MODEL}"
        assert local.state.get_meta("last_reconcile") == "0"  # the rebuild is scheduled
        assert local.registry.embed_provider == "openai"
        assert load_settings(local.path).embedding.identity == f"openai:{CLOUD_MODEL}"

    def test_cloud_to_local_clears_the_provider(self, cloud: World) -> None:
        cloud.manager.change_embedder(LOCAL, confirmed=True)
        assert cloud.saved() == {"model": LOCAL}
        assert cloud.state.get_meta(EMBEDDER_APPROVED_KEY) == LOCAL  # plain name again
        assert cloud.registry.embed_provider is None

    def test_between_cloud_providers_is_a_rebuild_even_for_the_same_model_name(
        self, cloud: World
    ) -> None:
        cloud.manager.change_embedder("mistral-embed", confirmed=True, provider="mistral")
        assert cloud.state.get_meta(EMBEDDER_APPROVED_KEY) == "mistral:mistral-embed"
        again = cloud.manager.change_embedder("mistral-embed", confirmed=True, provider="mistral")
        assert again is None  # already the embedder

    def test_it_needs_confirmation_and_changes_nothing_without_it(self, local: World) -> None:
        with pytest.raises(ModelChangeError, match="Confirm to continue"):
            local.manager.change_embedder(CLOUD_MODEL, provider="openai")
        assert local.state.get_meta(EMBEDDER_APPROVED_KEY) is None
        assert local.registry.embed_provider is None

    def test_an_unknown_provider_is_refused(self, local: World) -> None:
        with pytest.raises(ModelChangeError, match="no cloud provider named 'nope'"):
            local.manager.change_embedder(CLOUD_MODEL, confirmed=True, provider="nope")
        assert local.state.get_meta(EMBEDDER_APPROVED_KEY) is None

    def test_the_notice_can_be_read_without_changing_anything(self, local: World) -> None:
        notice = local.manager.embed_change_notice(CLOUD_MODEL, "openai")
        assert notice is not None and notice.files == 800
        assert local.state.get_meta(EMBEDDER_APPROVED_KEY) is None


class TestBestLocalEmbedder:
    def test_it_names_the_installed_embedder_even_while_search_is_in_the_cloud(
        self, cloud: World
    ) -> None:
        assert cloud.registry.resolve(ROLE_EMBED, GPU).model == CLOUD_MODEL
        assert cloud.registry.best_local_embedder(GPU) == LOCAL

    def test_it_is_none_when_no_embedding_model_is_installed(self, cloud: World) -> None:
        del cloud.client.models[LOCAL]
        cloud.registry.refresh()
        assert cloud.registry.best_local_embedder(GPU) is None
