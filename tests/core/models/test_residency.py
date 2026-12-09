import pytest

from localdoc_finder.core.models.hardware import Hardware
from localdoc_finder.core.models.residency import (
    Placement,
    PlacementChoice,
    local_chat_fits,
    plan_memory,
)


def gpu(total_gb: int) -> Hardware:
    return Hardware("GPU", total_gb * 1024, total_gb * 512, 32000, 16000, 8, True)


CPU_ONLY = Hardware(None, 0, 0, 12000, 8000, 8, True)
EMBED_4B = 2742  # qwen3-embedding:4b resident
CODER_7B = 5000  # qwen2.5-coder:7b (catalog)
LLAMA_3B = 2300  # llama3.2 (catalog)


@pytest.mark.parametrize(
    ("hardware", "chat_mb", "expected"),
    [
        (gpu(8), CODER_7B, Placement.SWAP),  # 7.6 GB > 6.8 GB usable
        (gpu(8), LLAMA_3B, Placement.BOTH_LOADED),
        (gpu(12), CODER_7B, Placement.BOTH_LOADED),
        (gpu(16), CODER_7B, Placement.BOTH_LOADED),
        (gpu(24), 14000, Placement.BOTH_LOADED),  # a 14B chat model beside the embedder
        (gpu(6), LLAMA_3B, Placement.BOTH_LOADED),  # 4.9 of 5.1 GB usable
        (gpu(6), CODER_7B, Placement.SWAP),
        (CPU_ONLY, LLAMA_3B, Placement.BOTH_LOADED),  # 4.9 GB of a 5.9 GB RAM budget
        (CPU_ONLY, CODER_7B, Placement.SWAP),
    ],
)
def test_auto_keeps_both_loaded_only_when_they_fit(
    hardware: Hardware, chat_mb: int, expected: Placement
) -> None:
    assert plan_memory(hardware, EMBED_4B, chat_mb).placement is expected


@pytest.mark.parametrize(
    ("hardware", "embed_mb", "chat_mb", "expected"),
    [
        (gpu(8), EMBED_4B, CODER_7B, False),  # 7.6 GB leaves 0.4 GB of 8 GB
        (gpu(8), EMBED_4B, LLAMA_3B, True),  # 5.0 GB leaves 3.0 GB: just enough
        (gpu(8), EMBED_4B, LLAMA_3B + 100, False),
        (gpu(24), EMBED_4B, 14000, True),  # a 14B chat model beside the embedder
        (gpu(24), EMBED_4B, 19000, False),
        (CPU_ONLY, EMBED_4B, CODER_7B, True),  # without a GPU, RAM is what both share
        (gpu(24), None, LLAMA_3B, False),  # unknown sizes never count as a fit
        (gpu(24), EMBED_4B, None, False),
    ],
)
def test_local_chat_needs_three_gb_left_free(
    hardware: Hardware, embed_mb: int | None, chat_mb: int | None, expected: bool
) -> None:
    assert local_chat_fits(hardware, embed_mb, chat_mb) is expected


def test_cloud_chat_leaves_only_the_embedder_local() -> None:
    plan = plan_memory(gpu(8), EMBED_4B, None, chat_local=False)
    assert plan.placement is Placement.CLOUD_CHAT
    assert plan.advice() == ()
    assert "only the embedder (2.7 GB) is local" in plan.summary()


def test_an_unknown_size_is_not_a_fit() -> None:
    assert plan_memory(gpu(24), EMBED_4B, None).placement is Placement.SWAP
    assert plan_memory(gpu(24), None, LLAMA_3B).placement is Placement.SWAP


def test_the_users_choice_wins_where_it_can() -> None:
    swap = plan_memory(gpu(24), EMBED_4B, LLAMA_3B, choice=PlacementChoice.SWAP)
    assert swap.placement is Placement.SWAP
    on_cpu = plan_memory(gpu(8), EMBED_4B, CODER_7B, choice=PlacementChoice.EMBED_ON_CPU)
    assert on_cpu.placement is Placement.EMBED_ON_CPU
    assert on_cpu.advice() == ()
    # without a GPU there is nothing to move off it
    no_gpu = plan_memory(CPU_ONLY, EMBED_4B, LLAMA_3B, choice=PlacementChoice.EMBED_ON_CPU)
    assert no_gpu.placement is Placement.BOTH_LOADED


def test_keep_both_that_does_not_fit_swaps_and_says_why() -> None:
    plan = plan_memory(gpu(8), EMBED_4B, CODER_7B, choice=PlacementChoice.KEEP_BOTH)
    assert plan.placement is Placement.SWAP
    assert plan.overridden
    assert plan.advice()[0].startswith("Keep both loaded was chosen")


def test_a_swap_explains_itself_and_what_would_help() -> None:
    plan = plan_memory(gpu(8), EMBED_4B, CODER_7B, embed_model="e", chat_model="c")
    assert not plan.fits_together
    assert plan.needed_mb == EMBED_4B + CODER_7B
    assert plan.summary() == (
        "embedder 2.7 GB + chat 4.9 GB of 6.8 GB usable VRAM (8.0 GB total): "
        "models swap: each answer waits a few seconds for a model to load."
    )
    assert plan.advice() == (
        "Pick a chat model under 4.1 GB to keep both loaded.",
        "Send Ask & Chat to a cloud provider: the embedder then stays loaded.",
        "Or embed searches on the CPU, so the chat model keeps the GPU.",
    )


def test_a_fit_reports_no_advice() -> None:
    plan = plan_memory(gpu(12), EMBED_4B, CODER_7B)
    assert plan.advice() == ()
    assert plan.summary().endswith("both stay loaded, no swapping.")
    assert "RAM" in plan_memory(CPU_ONLY, EMBED_4B, LLAMA_3B).summary()
