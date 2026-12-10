import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon
from tests.core.app.test_models_panel import wait_for

from localdoc_finder.entrypoints.app import main as app_main
from localdoc_finder.entrypoints.app.update_scheduler import UpdateScheduler
from localdoc_finder.infrastructure.store.sqlite import StateDb
from localdoc_finder.infrastructure.updates import Updater


class FakeManager:
    def __init__(self, latest: str | None) -> None:
        self.latest = latest
        self.checks = 0

    def get_current_version(self) -> str:
        return "1.0.0"

    def check_for_updates(self) -> object | None:
        self.checks += 1
        if not self.latest:
            return None
        return SimpleNamespace(TargetFullRelease=SimpleNamespace(Version=self.latest))

    def download_updates(self, info: object, progress: object = None) -> None:
        return None

    def apply_updates_and_restart(self, update: object) -> None:
        return None


def scheduler_for(
    tmp_path: Path, manager: FakeManager, enabled: bool = True
) -> tuple[UpdateScheduler, Updater]:
    updater = Updater(
        "https://github.com/x/y", state=StateDb(tmp_path), factory=lambda _url: manager
    )
    return UpdateScheduler(updater, lambda: enabled, startup_delay_ms=0), updater


def test_a_ready_update_is_announced_once(qapp: QApplication, tmp_path: Path) -> None:
    manager = FakeManager("1.1.0")
    scheduler, updater = scheduler_for(tmp_path, manager)
    versions: list[str] = []
    scheduler.ready.connect(versions.append)
    scheduler.tick()
    wait_for(qapp, lambda: bool(versions))
    assert versions == ["1.1.0"]
    scheduler._on_done(updater.outcome)  # the same version again: no second notification
    assert versions == ["1.1.0"]


def test_nothing_runs_when_auto_check_is_off(qapp: QApplication, tmp_path: Path) -> None:
    manager = FakeManager("1.1.0")
    scheduler, _ = scheduler_for(tmp_path, manager, enabled=False)
    scheduler.tick()
    qapp.processEvents()
    assert manager.checks == 0


def test_a_check_is_only_made_once_a_day(qapp: QApplication, tmp_path: Path) -> None:
    manager = FakeManager(None)
    scheduler, _ = scheduler_for(tmp_path, manager)
    scheduler.tick()
    wait_for(qapp, lambda: manager.checks == 1 and not scheduler._busy)
    scheduler.tick()
    qapp.processEvents()
    assert manager.checks == 1


def test_no_second_check_while_one_is_running(qapp: QApplication, tmp_path: Path) -> None:
    manager = FakeManager(None)
    scheduler, _ = scheduler_for(tmp_path, manager)
    scheduler._busy = True
    scheduler.tick()
    qapp.processEvents()
    assert manager.checks == 0


def test_start_arms_the_hourly_timer(qapp: QApplication, tmp_path: Path) -> None:
    scheduler, _ = scheduler_for(tmp_path, FakeManager(None))
    scheduler.start()
    assert scheduler._timer.isActive()
    scheduler.stop()
    assert not scheduler._timer.isActive()


def test_announcing_shows_the_restart_action_and_a_message(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        QSystemTrayIcon, "showMessage", lambda _self, _t, text, *_a: messages.append(text)
    )
    tray = QSystemTrayIcon()
    menu = QMenu()
    action = menu.addAction("Restart to update")
    action.setVisible(False)
    app_main.announce_update(tray, action, "1.1.0")
    assert action.isVisible()
    assert "1.1.0" in messages[0]


def test_auto_check_setting_is_read_fresh(tmp_path: Path) -> None:
    from localdoc_finder.infrastructure.settings_io import set_setting

    path = tmp_path / "settings.toml"
    enabled = app_main.auto_check_enabled(path)
    assert enabled()  # no file: the default is on
    set_setting(path, ["updates", "auto_check"], False)
    assert not enabled()
    path.write_text("not = [valid", encoding="utf-8")
    assert enabled()  # an unreadable file must not silently turn updates off


def test_a_crashing_check_still_clears_the_busy_flag(qapp: QApplication) -> None:
    class Exploding:
        def due(self) -> bool:
            return True

        def find(self) -> object:
            raise MemoryError("native layer blew up")

    scheduler = UpdateScheduler(Exploding(), lambda: True, startup_delay_ms=10**9)  # type: ignore[arg-type]
    scheduler.tick()
    deadline = time.time() + 5
    while scheduler._busy and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert not scheduler._busy  # without this, no update check would ever run again
    scheduler.tick()
    assert scheduler._busy  # and the next hourly tick can start one


def test_ready_update_shows_the_notes_and_restarts_only_on_yes(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(QSystemTrayIcon, "showMessage", lambda *_a: None)
    updater = Updater("https://github.com/x/y", factory=lambda _url: ReleaseWithNotes("1.1.0"))
    updater.check()
    restarts: list[int] = []
    monkeypatch.setattr(updater, "restart_to_update", lambda: restarts.append(1))
    menu = QMenu()
    action = menu.addAction("Restart to update")
    shown: list[tuple[str, str]] = []

    def answer(answer_yes: bool) -> object:
        def show(version: str, notes: str) -> bool:
            shown.append((version, notes))
            return answer_yes

        return show

    tray = QSystemTrayIcon()
    app_main.on_update_ready(tray, action, updater, "1.1.0", answer(False))
    assert shown == [("1.1.0", "- Faster search")]
    assert restarts == []
    app_main.on_update_ready(tray, action, updater, "1.1.0", answer(True))  # type: ignore[arg-type]
    assert restarts == [1]


class ReleaseWithNotes(FakeManager):
    def check_for_updates(self) -> object | None:
        release = SimpleNamespace(Version=self.latest, NotesMarkdown="- Faster search")
        return SimpleNamespace(TargetFullRelease=release)


def test_whats_new_dialog_renders_the_notes(qapp: QApplication) -> None:
    from localdoc_finder.entrypoints.app.whats_new import NO_NOTES, WhatsNewDialog

    dialog = WhatsNewDialog("1.1.0", "## New\n- Faster search")
    assert "Faster search" in dialog.notes.toPlainText()
    assert "1.1.0" in dialog.windowTitle()
    assert NO_NOTES in WhatsNewDialog("1.1.0", "  ").notes.toPlainText()


def test_a_found_release_is_announced_before_it_downloads(
    qapp: QApplication, tmp_path: Path
) -> None:
    scheduler, _ = scheduler_for(tmp_path, FakeManager("1.1.0"))
    events: list[str] = []
    scheduler.found.connect(lambda version: events.append(f"found {version}"))
    scheduler.ready.connect(lambda version: events.append(f"ready {version}"))
    scheduler.tick()
    wait_for(qapp, lambda: len(events) == 2)
    assert events == ["found 1.1.0", "ready 1.1.0"]


def test_a_failed_download_is_reported(qapp: QApplication, tmp_path: Path) -> None:
    class Broken(FakeManager):
        def download_updates(self, info: object, progress: object = None) -> None:
            raise OSError("disk full")

    scheduler, _ = scheduler_for(tmp_path, Broken("1.1.0"))
    failures: list[int] = []
    scheduler.failed.connect(lambda: failures.append(1))
    scheduler.tick()
    wait_for(qapp, lambda: bool(failures))
    assert not scheduler._busy


def test_the_tray_says_downloading_then_restart(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(QSystemTrayIcon, "showMessage", lambda *_a: None)
    menu = QMenu()
    action = menu.addAction(app_main.RESTART_TO_UPDATE)
    action.setVisible(False)
    app_main.announce_download(action, "1.1.0")
    assert action.isVisible()
    assert not action.isEnabled()  # nothing to restart into yet
    assert action.text() == "Downloading update 1.1.0…"
    app_main.announce_update(QSystemTrayIcon(), action, "1.1.0")
    assert action.isEnabled()
    assert action.text() == app_main.RESTART_TO_UPDATE


def test_a_failed_download_hides_the_tray_entry_but_not_a_ready_one(qapp: QApplication) -> None:
    menu = QMenu()
    action = menu.addAction(app_main.RESTART_TO_UPDATE)
    app_main.announce_download(action, "1.1.0")
    app_main.withdraw_download(action)
    assert not action.isVisible()
    action.setEnabled(True)
    action.setVisible(True)  # an update that is already downloaded
    app_main.withdraw_download(action)
    assert action.isVisible()
