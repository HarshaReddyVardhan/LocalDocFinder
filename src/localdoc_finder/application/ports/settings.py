"""Settings-writing port: how core code changes ``settings.toml`` without knowing the file I/O."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class SettingsWriter(Protocol):
    """Validated, atomic writes of user settings. The adapter is ``infrastructure.settings_io``."""

    def set_setting(self, path: Path, keys: Sequence[str], value: object) -> None:
        """Set ``keys`` (such as ``["models", "overrides", "chat"]``); ``None`` removes the key."""
        ...

    def set_settings(self, path: Path, changes: Sequence[tuple[Sequence[str], object]]) -> None:
        """Apply several changes as one validated, atomic write."""
        ...
