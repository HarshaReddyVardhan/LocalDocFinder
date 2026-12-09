"""Pure "can the embedder and the chat model stay loaded together" rules.

Swapping costs seconds per answer: the embedder leaves the GPU, the chat model loads, and the next
search loads the embedder again. When both fit in the machine's memory with headroom they stay
loaded together; when they do not, the user can choose to embed queries on the CPU instead, or
move chat to a cloud provider, and the plan says which of those would help.
"""

from dataclasses import dataclass, replace
from enum import StrEnum

from localdoc_finder.core.models.fit import budget_mb
from localdoc_finder.core.models.hardware import Hardware

# Share of total VRAM our two models may fill together: the desktop, the browser and the CUDA
# context of each loaded model need the rest.
GPU_HEADROOM_FRACTION = 0.85
_MB_PER_GB = 1024
# Memory left free when the embedder and a local chat model are both loaded. Below this the
# desktop, the browser and the CUDA contexts push a model out mid-answer, and every answer slows
# to a crawl; a machine that cannot keep this much free answers through a cloud provider instead.
MIN_FREE_BESIDE_MODELS_MB = 3 * _MB_PER_GB


def local_chat_fits(hardware: Hardware, embed_mb: int | None, chat_mb: int | None) -> bool:
    """Whether the embedder and a local chat model fit together with room to spare.

    Measured against total VRAM, or total RAM on a machine without a GPU. An unknown size is not
    a fit: guessing wrong slows every answer.
    """
    if embed_mb is None or chat_mb is None:
        return False
    total = hardware.vram_total_mb if hardware.has_gpu else hardware.ram_total_mb
    return embed_mb + chat_mb + MIN_FREE_BESIDE_MODELS_MB <= total


class Placement(StrEnum):
    """Where the embedder lives while a local chat model is loaded."""

    BOTH_LOADED = "both_loaded"  # both on the GPU (or both in RAM on a CPU-only machine)
    EMBED_ON_CPU = "embed_on_cpu"  # chat on the GPU, query embeddings on the CPU
    SWAP = "swap"  # the embedder is unloaded before the chat model loads
    CLOUD_CHAT = "cloud_chat"  # chat runs in the cloud: only the embedder is local


class PlacementChoice(StrEnum):
    """What the user asked for in Settings."""

    AUTO = "auto"  # keep both loaded when they fit, else swap
    KEEP_BOTH = "keep_both"  # keep both loaded when they fit (else swap, with a notice)
    EMBED_ON_CPU = "embed_on_cpu"
    SWAP = "swap"


@dataclass(frozen=True)
class MemoryPlan:
    """The placement chosen for this machine and these models, with the numbers behind it."""

    placement: Placement
    choice: PlacementChoice
    on_gpu: bool
    budget_mb: int  # what both models may fill together
    total_mb: int  # VRAM (or RAM on a CPU-only machine) the budget is a share of
    embed_mb: int | None
    chat_mb: int | None
    embed_model: str | None = None
    chat_model: str | None = None
    embed_cloud: bool = False  # search embeds in the cloud: it holds no memory here

    @property
    def needed_mb(self) -> int | None:
        if self.embed_mb is None or self.chat_mb is None:
            return None
        return self.embed_mb + self.chat_mb

    @property
    def fits_together(self) -> bool:
        needed = self.needed_mb
        return needed is not None and needed <= self.budget_mb

    @property
    def overridden(self) -> bool:
        """The user asked to keep both loaded, but they do not fit."""
        keep_both = self.choice is PlacementChoice.KEEP_BOTH
        return keep_both and self.placement is not Placement.BOTH_LOADED

    def summary(self) -> str:
        """One line for Settings and ``ldf models``."""
        if self.embed_cloud:
            return self._cloud_embed_summary()
        if self.placement is Placement.CLOUD_CHAT:
            return f"Chat runs in the cloud; only the embedder ({_gb(self.embed_mb)}) is local."
        memory = "VRAM" if self.on_gpu else "RAM"
        sizes = (
            f"embedder {_gb(self.embed_mb)} + chat {_gb(self.chat_mb)} "
            f"of {_gb(self.budget_mb)} usable {memory} ({_gb(self.total_mb)} total)"
        )
        outcome = {
            Placement.BOTH_LOADED: "both stay loaded, no swapping",
            Placement.EMBED_ON_CPU: "chat keeps the GPU; searches embed on the CPU",
            Placement.SWAP: "models swap: each answer waits a few seconds for a model to load",
        }[self.placement]
        return f"{sizes}: {outcome}."

    def _cloud_embed_summary(self) -> str:
        if self.placement is Placement.CLOUD_CHAT:
            return "Search and chat run in the cloud; no model is loaded on this PC."
        memory = "VRAM" if self.on_gpu else "RAM"
        return (
            f"Search runs in the cloud; chat {_gb(self.chat_mb)} of {_gb(self.budget_mb)} usable "
            f"{memory} ({_gb(self.total_mb)} total): nothing to swap."
        )

    def advice(self) -> tuple[str, ...]:
        """What would stop the swapping; empty when nothing swaps."""
        if self.placement is not Placement.SWAP:
            return ()
        tips: list[str] = []
        if self.overridden:
            tips.append("Keep both loaded was chosen, but the two models do not fit together.")
        if self.embed_mb is not None and self.embed_mb < self.budget_mb:
            room = self.budget_mb - self.embed_mb
            tips.append(f"Pick a chat model under {_gb(room)} to keep both loaded.")
        tips.append("Send Ask & Chat to a cloud provider: the embedder then stays loaded.")
        if self.on_gpu:
            tips.append("Or embed searches on the CPU, so the chat model keeps the GPU.")
        return tuple(tips)


def plan_memory(
    hardware: Hardware,
    embed_mb: int | None,
    chat_mb: int | None,
    *,
    chat_local: bool = True,
    choice: PlacementChoice = PlacementChoice.AUTO,
    embed_model: str | None = None,
    chat_model: str | None = None,
    embed_cloud: bool = False,
) -> MemoryPlan:
    """Decide where the embedder lives while a chat model is loaded.

    An unknown size is treated as not fitting: keeping both loaded on a guess could push a model
    out of VRAM mid-answer, which is slower than a planned swap. A cloud embedder (``embed_cloud``,
    size 0) never competes with the chat model for memory, so there is nothing to swap.
    """
    if hardware.has_gpu:
        total = hardware.vram_total_mb
        budget = int(total * GPU_HEADROOM_FRACTION)
    else:
        total = hardware.ram_total_mb
        budget = budget_mb(hardware, total=True)
    plan = MemoryPlan(
        Placement.SWAP,
        choice,
        hardware.has_gpu,
        budget,
        total,
        embed_mb,
        chat_mb,
        embed_model,
        chat_model,
        embed_cloud,
    )
    return replace(plan, placement=_placement(plan, chat_local))


def _placement(plan: MemoryPlan, chat_local: bool) -> Placement:
    if not chat_local:
        return Placement.CLOUD_CHAT
    if plan.embed_cloud:
        return Placement.BOTH_LOADED  # the chat model has the memory to itself
    if plan.choice is PlacementChoice.SWAP:
        return Placement.SWAP
    if plan.choice is PlacementChoice.EMBED_ON_CPU and plan.on_gpu:
        return Placement.EMBED_ON_CPU
    return Placement.BOTH_LOADED if plan.fits_together else Placement.SWAP


def _gb(mb: int | None) -> str:
    return "?" if mb is None else f"{mb / _MB_PER_GB:.1f} GB"
