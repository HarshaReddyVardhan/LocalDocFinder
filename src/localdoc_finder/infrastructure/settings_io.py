"""Writing user settings back to ``settings.toml`` (model overrides, embedder changes).

Only the keys the user changed are stored, so new defaults keep flowing in. A change is
validated against the full schema before the file is replaced, and the replace is atomic.

Several processes write this file (the tray app, the command line, the setup wizard), so a
change is a locked read-modify-write: two of them cannot overwrite each other's edit.
"""

import msvcrt
import os
import time
import tomllib
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import tomli_w

from localdoc_finder.application.settings import (
    DATA_DIR_NAME,
    SCHEMA_VERSION,
    SETTINGS_FILENAME,
    RawSettings,
    Settings,
    SettingsError,
    default_data_dir,
    legacy_data_dir,
    local_base,
    migrate,
    old_name_data_dir,
)
from localdoc_finder.infrastructure.data_migration import migrate_legacy_data, rename_data_dir

LOCK_TIMEOUT_SECONDS = 10.0
LOCK_POLL_SECONDS = 0.05
REPLACE_ATTEMPTS = 6  # Windows refuses to replace a file another program has open
REPLACE_RETRY_SECONDS = 0.05


def set_setting(path: Path, keys: Sequence[str], value: object) -> None:
    """Set ``keys`` (a path such as ``["models", "overrides", "chat"]``) to ``value``.

    ``value=None`` removes the key. Raises ``SettingsError`` and leaves the file untouched if
    the result would not validate.
    """
    set_settings(path, [(keys, value)])


def set_settings(path: Path, changes: Sequence[tuple[Sequence[str], object]]) -> None:
    """Apply several ``set_setting`` changes as one validated, atomic write.

    Needed when the settings are only valid together (coverage "chosen" needs its folders).
    """
    with _locked(path):
        data = _read(path)
        for keys, value in changes:
            node = data
            for key in keys[:-1]:
                child = node.get(key)
                if not isinstance(child, dict):
                    child = {}
                    node[key] = child
                node = child
            if value is None:
                node.pop(keys[-1], None)
            else:
                node[keys[-1]] = value
        # What is stored is the upgraded layout: writing the old one back under a new version
        # number would leave a file that claims to be current and is not.
        _write_atomic(path, _validated(data, path))


class FileSettingsWriter:
    """The ``SettingsWriter`` port over ``settings.toml`` (a locked, atomic read-modify-write)."""

    def set_setting(self, path: Path, keys: Sequence[str], value: object) -> None:
        set_setting(path, keys, value)

    def set_settings(self, path: Path, changes: Sequence[tuple[Sequence[str], object]]) -> None:
        set_settings(path, changes)


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Hold an exclusive cross-process lock on ``<path>.lock`` for the whole change."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.with_name(path.name + ".lock").open("a+")
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    try:
        while True:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise SettingsError(
                        f"another program is saving {path.name}; try again"
                    ) from None
                time.sleep(LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            with suppress(OSError):
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    finally:
        handle.close()


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise SettingsError(f"cannot read {path}: {exc}") from exc


def _validated(data: dict[str, Any], path: Path) -> dict[str, Any]:
    """The migrated settings, checked against the full schema."""
    try:
        migrated = migrate(data)
        migrated.setdefault("schema_version", SCHEMA_VERSION)
        Settings(**migrated)
    except ValueError as exc:  # pydantic.ValidationError subclasses ValueError
        raise SettingsError(f"refusing to write invalid settings to {path}: {exc}") from exc
    return migrated


def _write_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write beside the target under a name nobody else uses, flush to disk, then swap it in."""
    temp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("wb") as handle:
            tomli_w.dump(data, handle)
            handle.flush()
            os.fsync(handle.fileno())  # a crash after the swap must not leave an empty file
        _replace_with_retry(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _replace_with_retry(temp: Path, path: Path) -> None:
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            temp.replace(path)
            return
        except PermissionError:  # an antivirus scan or a reader has the target open for a moment
            if attempt == REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(REPLACE_RETRY_SECONDS * (attempt + 1))


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from ``path`` (default ``<data dir>/settings.toml``); missing is fine."""
    toml_path = path if path is not None else _default_settings_path()
    raw: RawSettings = {}
    if toml_path.is_file():
        try:
            with toml_path.open("rb") as handle:
                raw = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise SettingsError(f"cannot read {toml_path}: {exc}") from exc
    try:
        data = migrate(raw)
        unknown = sorted(set(data) - set(Settings.model_fields))
        if unknown:
            raise SettingsError(f"unknown settings keys in {toml_path}: {', '.join(unknown)}")
        # A repo's own .env must not steer the app (an Ollama host or cloud URL, for instance),
        # so only the .env beside settings.toml counts.
        # ``_env_file`` is a runtime option of pydantic-settings that its stubs do not declare.
        data.pop("settings_file", None)  # the file cannot name itself; it is recorded below
        return Settings(
            **{**data, "_env_file": toml_path.parent / ".env", "settings_file": toml_path}
        )
    except ValueError as exc:  # pydantic.ValidationError subclasses ValueError
        if isinstance(exc, SettingsError):
            raise
        raise SettingsError(f"invalid settings in {toml_path}: {exc}") from exc


def _default_settings_path() -> Path:
    override = os.environ.get("LDF_STORAGE__DATA_DIR")
    if override:
        return Path(override) / SETTINGS_FILENAME
    rename_data_dir(old_name_data_dir(), local_base() / DATA_DIR_NAME)
    migrate_legacy_data(legacy_data_dir(), default_data_dir())
    return default_data_dir() / SETTINGS_FILENAME
