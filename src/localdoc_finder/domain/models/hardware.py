"""What the machine has and how busy it is: plain values the probes fill in."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Hardware:
    gpu_name: str | None
    vram_total_mb: int
    vram_free_mb: int
    ram_total_mb: int
    ram_free_mb: int
    cpu_count: int
    on_ac: bool

    @property
    def has_gpu(self) -> bool:
        return self.gpu_name is not None


@dataclass(frozen=True)
class Load:
    """How busy the machine is right now, in percent."""

    cpu_percent: float
    gpu_percent: int | None  # None without a readable NVIDIA GPU
