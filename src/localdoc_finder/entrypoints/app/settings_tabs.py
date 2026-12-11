"""The Settings window's tabs. Each is a small widget over ``SettingsController``."""

from collections.abc import Callable

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from localdoc_finder.application.indexing.indexing_control import IndexingControl
from localdoc_finder.application.models.benchmark import BenchKind, Verdict, judge
from localdoc_finder.application.settings import SettingsError
from localdoc_finder.application.settings_schema import OptionSpec, editable_options
from localdoc_finder.entrypoints.app.models_panel import ModelsPanel
from localdoc_finder.entrypoints.app.scope_editor import ScopeEditor, pick_folder
from localdoc_finder.entrypoints.app.settings_controller import SettingsController, app_version
from localdoc_finder.entrypoints.app.theme import LAYOUT_CHOICES, THEME_CHOICES, section_title
from localdoc_finder.entrypoints.app.whats_new import NO_NOTES
from localdoc_finder.infrastructure.updates import DOWNLOADED_PERCENT, UpdateKind, UpdateOutcome

KEY_PROMPT_TITLE = "API key"
THEME_LABELS = {"system": "Follow Windows", "light": "Light", "dark": "Dark"}
LAYOUT_LABELS = {
    "popup": "Classic popup (search bar under the hotkey)",
    "workspace": "Workspace (sidebar, results and an inspector)",
}
LAYOUT_RESTART = "Window layout saved. It applies the next time LocalDoc Finder starts."
ADVANCED_HINT = (
    "Every other option. Changes are checked and saved at once; indexing options apply from "
    "the next indexing run."
)


def ask_secret(provider: str) -> str | None:
    """Password-style prompt; the key is never shown or logged."""
    text, accepted = QInputDialog.getText(
        None, KEY_PROMPT_TITLE, f"API key for {provider}:", QLineEdit.EchoMode.Password
    )
    return text if accepted and text.strip() else None


def saved_toast_text(done: str) -> str:
    """The short head of a confirmation ("saved; the watcher re-scans…" becomes "Saved")."""
    head = done.split(";", maxsplit=1)[0].split(":", maxsplit=1)[0].strip()
    return head[:1].upper() + head[1:]


class SettingsTab(QWidget):
    """A tab reports problems and confirmations through ``message``."""

    message = Signal(str)
    toast = Signal(str, str)  # text and kind ("success" or "error"): the window shows a toast

    def __init__(self, controller: SettingsController) -> None:
        super().__init__()
        self._controller = controller

    def refresh(self) -> None:
        """Re-read settings from disk and redraw."""

    def _guard(self, action: Callable[[], object], done: str = "") -> bool:
        try:
            action()
        except (SettingsError, OSError, RuntimeError) as exc:
            self.message.emit(str(exc))
            self.toast.emit(str(exc), "error")
            return False
        if done:
            self.message.emit(done)
            self.toast.emit(saved_toast_text(done), "success")
        return True


class GeneralTab(SettingsTab):
    hotkey_changed = Signal(str)

    def __init__(
        self,
        controller: SettingsController,
        choose_folder: Callable[[], str | None] = pick_folder,
        *,
        show_scope: bool = True,
    ) -> None:
        super().__init__(controller)
        self.hotkey = QLineEdit()
        self.apply_hotkey = QPushButton("Apply")
        self.start_with_windows = QCheckBox("Start with Windows")
        self.theme = QComboBox()
        for choice in THEME_CHOICES:
            self.theme.addItem(THEME_LABELS[choice], choice)
        self.layout_choice = QComboBox()
        for choice in LAYOUT_CHOICES:
            self.layout_choice.addItem(LAYOUT_LABELS[choice], choice)
        self.scope = ScopeEditor(choose_folder)
        self.save_scope = QPushButton("Save what to index")

        hotkey_row = QHBoxLayout()
        hotkey_row.addWidget(self.hotkey, 1)
        hotkey_row.addWidget(self.apply_hotkey)
        layout = QVBoxLayout(self)
        layout.addWidget(section_title("Search hotkey"))
        layout.addLayout(hotkey_row)
        layout.addWidget(self.start_with_windows)
        layout.addWidget(section_title("Appearance"))
        layout.addWidget(self.theme)
        layout.addWidget(self.layout_choice)
        if show_scope:  # the setup wizard has a page of its own for this
            layout.addWidget(section_title("What to index"))
            layout.addWidget(self.scope, 1)
            layout.addWidget(self.save_scope)
        else:
            self.scope.hide()
            self.save_scope.hide()

        self.refresh()
        self.apply_hotkey.clicked.connect(self._apply_hotkey)
        self.hotkey.returnPressed.connect(self._apply_hotkey)
        self.start_with_windows.clicked.connect(self._toggle_autostart)
        self.theme.activated.connect(self._choose_theme)
        self.layout_choice.activated.connect(self._choose_layout)
        self.save_scope.clicked.connect(self._save_scope)
        self.scope.changed.connect(lambda: self.save_scope.setEnabled(self.scope.is_valid()))

    def refresh(self) -> None:
        settings = self._controller.settings()
        self.hotkey.setText(settings.search.hotkey)
        self.start_with_windows.setChecked(settings.app.start_with_windows)
        self.theme.setCurrentIndex(self.theme.findData(settings.app.theme))
        self.layout_choice.setCurrentIndex(self.layout_choice.findData(settings.app.layout))
        self.scope.load(settings.scope)

    def _apply_hotkey(self) -> None:
        holder: list[str] = []
        if self._guard(lambda: holder.append(self._controller.set_hotkey(self.hotkey.text()))):
            self.hotkey.setText(holder[0])
            self.hotkey_changed.emit(holder[0])
            self.message.emit(f"hotkey set to {holder[0]}")

    def _toggle_autostart(self, checked: bool) -> None:
        if not self._guard(lambda: self._controller.set_start_with_windows(checked)):
            self.refresh()

    def _choose_theme(self, index: int) -> None:
        if not self._guard(lambda: self._controller.set_theme(self.theme.itemData(index))):
            self.refresh()

    def _choose_layout(self, index: int) -> None:
        choice = self.layout_choice.itemData(index)
        if not self._guard(lambda: self._controller.set_layout(choice), LAYOUT_RESTART):
            self.refresh()

    def _save_scope(self) -> None:
        choice = self.scope.choice()
        self._guard(
            lambda: self._controller.set_scope(
                choice.coverage, choice.roots, choice.file_types, custom_kinds=choice.kinds
            ),
            "saved; the watcher re-scans within a minute, and files outside the new scope "
            "leave the index",
        )


REFRESH_MS = 2000
INDEXING_NOTE = (
    "Pausing keeps everything done so far. Starting again continues from the saved list of "
    "waiting files; only the files being processed at the moment of the pause are redone. "
    "Indexing only runs while the PC is plugged in. A very large file is processed in one "
    "piece, so pausing may take a moment."
)


class IndexingTab(SettingsTab):
    """Start and pause indexing by hand, with live progress (useful for the first big scan)."""

    def __init__(self, controller: SettingsController, indexing: IndexingControl) -> None:
        super().__init__(controller)
        self._indexing = indexing
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.start = QPushButton("Start indexing now")
        self.pause = QPushButton("Pause indexing")
        self.rebuild = QPushButton("Rebuild index from scratch…")
        note = QLabel(INDEXING_NOTE)
        note.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start)
        buttons.addWidget(self.pause)
        buttons.addWidget(self.rebuild)
        buttons.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addWidget(self.bar)
        layout.addLayout(buttons)
        layout.addWidget(note)
        layout.addStretch(1)
        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        self.start.clicked.connect(lambda: self._act(lambda: self._indexing.start().message))
        self.pause.clicked.connect(lambda: self._act(self._indexing.pause))
        self.rebuild.clicked.connect(self._rebuild)

    def refresh(self) -> None:
        status = self._indexing.status()
        self.status.setText(status.summary)
        self.bar.setValue(int(status.fraction * 100))
        self.start.setEnabled(status.paused or (not status.running and status.waiting > 0))
        self.pause.setEnabled(status.running and not status.paused)

    def _rebuild(self) -> None:
        if confirm_rebuild_dialog():
            self._act(lambda: self._indexing.rebuild().message)

    def _act(self, action: Callable[[], str]) -> None:
        self.message.emit(action())
        self.refresh()

    def showEvent(self, event: object) -> None:  # noqa: N802
        super().showEvent(event)  # type: ignore[arg-type]
        self.refresh()
        self._timer.start()  # live numbers only while the tab is on screen

    def hideEvent(self, event: object) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)  # type: ignore[arg-type]


class ModelsTab(SettingsTab):
    """The existing Models/Health panel, plus the speed-test results from setup."""

    def __init__(self, controller: SettingsController, panel: ModelsPanel) -> None:
        super().__init__(controller)
        self.panel = panel
        self.speed = QLabel("")
        self.speed.setWordWrap(True)
        panel.status_changed.connect(self._panel_status)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(panel, 1)
        layout.addWidget(section_title("Speed tests (from setup)"))
        layout.addWidget(self.speed)

    def _panel_status(self, text: str) -> None:
        self.message.emit(text)
        if text == "saved":
            self.toast.emit("Models saved", "success")
        elif text.startswith("⚠"):
            self.toast.emit(text.removeprefix("⚠").strip(), "error")

    def refresh(self) -> None:
        self.panel.activate()  # loads data and starts the health dashboard refresh
        self.speed.setText(self._speed_text())

    def _speed_text(self) -> str:
        results = self._controller.speed_tests()
        if not results:
            return "Not measured yet. Run setup again to measure your models."
        lines = []
        for result in sorted(results, key=lambda r: (r.kind is BenchKind.CHAT, r.model)):
            note = "  (slow on this machine)" if judge(result) is Verdict.SLOW else ""
            lines.append(f"{result.model}: {result.rate:.1f} {result.unit}{note}")
        return "\n".join(lines)


class _CheckSignals(QObject):
    found = Signal(object)  # UpdateOutcome of the quick look, shown before any download
    progress = Signal(int)  # download percentage
    done = Signal(object)  # the final UpdateOutcome


class _CheckJob(QRunnable):
    """Find first and say so at once; only then download (which may take minutes)."""

    def __init__(self, controller: SettingsController, signals: _CheckSignals) -> None:
        super().__init__()
        self._controller = controller
        self._signals = signals

    def run(self) -> None:
        found = self._controller.find_update()
        if found.kind is not UpdateKind.AVAILABLE:
            self._signals.done.emit(found)
            return
        self._signals.found.emit(found)
        self._signals.done.emit(self._controller.download_update(self._signals.progress.emit))


class UpdatesTab(SettingsTab):
    def __init__(self, controller: SettingsController, pool: QThreadPool | None = None) -> None:
        super().__init__(controller)
        self._pool = pool or QThreadPool.globalInstance()
        self._signals = _CheckSignals()
        self._signals.found.connect(self._show_found)
        self._signals.progress.connect(self._show_progress)
        self._signals.done.connect(self._show_outcome)
        self._found_version = ""
        self.auto_check = QCheckBox("Check for updates automatically")
        self.check_now = QPushButton("Check now")
        self.restart = QPushButton("Restart to update")
        self.restart.setVisible(False)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        self.download_bar = QProgressBar()
        self.download_bar.setRange(0, DOWNLOADED_PERCENT)
        self.download_bar.setVisible(False)
        self.notes = QTextBrowser()  # the release notes of a downloaded update
        self.notes.setOpenExternalLinks(True)
        self.notes.setVisible(False)
        layout = QVBoxLayout(self)
        layout.addWidget(self.auto_check)
        layout.addWidget(self.check_now, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.result)
        layout.addWidget(self.download_bar)
        layout.addWidget(self.notes)
        layout.addWidget(self.restart, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        self.refresh()
        self.auto_check.clicked.connect(
            lambda on: self._guard(lambda: self._controller.set_auto_check(on), "saved")
        )
        self.check_now.clicked.connect(self._check)
        self.restart.clicked.connect(lambda: self._guard(self._controller.restart_to_update))

    def refresh(self) -> None:
        self.auto_check.setChecked(self._controller.settings().updates.auto_check)

    def _check(self) -> None:
        """The check downloads a release, so it runs in the background."""
        self.check_now.setEnabled(False)
        self.result.setText("Checking…")
        self._pool.start(_CheckJob(self._controller, self._signals))

    def _show_found(self, outcome: UpdateOutcome) -> None:
        """Seconds after the click: the release exists; the download is starting (or running)."""
        self._found_version = outcome.version or ""
        self.result.setText(outcome.message)
        self.download_bar.setVisible(True)
        self._show_progress(outcome.progress or 0)

    def _show_progress(self, percent: int) -> None:
        self.download_bar.setValue(percent)
        if percent >= DOWNLOADED_PERCENT:  # Velopack is now rebuilding the package from the delta
            self.download_bar.setRange(0, 0)  # busy, with no percentage to show
            self.result.setText(f"Preparing version {self._found_version}…")
        else:
            self.result.setText(f"Downloading version {self._found_version}… {percent}%")

    def _show_outcome(self, outcome: UpdateOutcome) -> None:
        self.check_now.setEnabled(True)
        self.download_bar.setVisible(False)
        self.download_bar.setRange(0, DOWNLOADED_PERCENT)
        self.result.setText(outcome.message)
        ready = outcome.kind is UpdateKind.READY
        self.restart.setVisible(ready)
        self.notes.setVisible(ready)
        if ready:
            self.notes.setMarkdown(outcome.notes or NO_NOTES)


def confirm_rebuild_dialog() -> bool:
    answer = QMessageBox.question(
        None,
        "Rebuild index",
        "Delete the search index and index every file again from scratch?\n\n"
        "Your files are not touched. Search finds fewer results until indexing has caught up.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


def confirm_delete_dialog() -> bool:
    answer = QMessageBox.warning(
        None,
        "Delete my data",
        "This removes the search index, settings and logs, and closes LocalDoc Finder.\n"
        "Your files and Ollama models are not touched. Continue?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        QMessageBox.StandardButton.Cancel,
    )
    return answer == QMessageBox.StandardButton.Yes


class AboutTab(SettingsTab):
    def __init__(
        self,
        controller: SettingsController,
        confirm_delete: Callable[[], bool] = confirm_delete_dialog,
        quit_app: Callable[[], None] = lambda: QApplication.quit(),  # noqa: PLW0108
    ) -> None:
        super().__init__(controller)
        self._confirm_delete = confirm_delete
        self._quit_app = quit_app
        self.version = section_title(f"LocalDoc Finder {app_version()}")
        self.data_folder = QLabel("")
        self.data_folder.setWordWrap(True)
        self.open_folder = QPushButton("Open data folder")
        self.delete_data = QPushButton("Delete my data…")
        buttons = QHBoxLayout()
        buttons.addWidget(self.open_folder)
        buttons.addWidget(self.delete_data)
        buttons.addStretch(1)
        layout = QFormLayout(self)
        layout.addRow(self.version)
        layout.addRow("Data folder", self.data_folder)
        layout.addRow(buttons)
        self.refresh()
        self.open_folder.clicked.connect(self._open)
        self.delete_data.clicked.connect(self._delete)

    def refresh(self) -> None:
        self.data_folder.setText(str(self._controller.settings_path.parent))

    def _delete(self) -> None:
        if self._confirm_delete() and self._guard(self._controller.delete_my_data):
            self._quit_app()

    def _open(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._controller.settings_path.parent)))


class AdvancedTab(SettingsTab):
    """Every other option, generated from the settings schema: a new option shows up here
    without UI code. Each change is validated against the whole schema and saved at once."""

    def __init__(self, controller: SettingsController) -> None:
        super().__init__(controller)
        self.options = editable_options()
        self.editors: dict[tuple[str, ...], QWidget] = {}
        body = QWidget()
        column = QVBoxLayout(body)
        hint = QLabel(ADVANCED_HINT)
        hint.setWordWrap(True)
        column.addWidget(hint)
        sections: dict[str, QFormLayout] = {}
        for option in self.options:
            form = sections.get(option.section)
            if form is None:
                group = QGroupBox(option.section.capitalize())
                form = sections[option.section] = QFormLayout(group)
                column.addWidget(group)
            editor = self._editor(option)
            self.editors[option.path] = editor
            form.addRow(option.label, editor)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        layout = QVBoxLayout(self)
        layout.addWidget(scroll)
        self.refresh()

    def _editor(self, option: OptionSpec) -> QWidget:
        if option.kind == "bool":
            box = QCheckBox()
            box.clicked.connect(lambda checked, o=option: self._save(o, lambda: checked))
            return box
        if option.kind == "choice":
            combo = QComboBox()
            combo.addItems([*([""] if option.optional else []), *option.choices])
            combo.activated.connect(
                lambda _i, o=option, c=combo: self._save(o, lambda: c.currentText() or None)
            )
            return combo
        line = QLineEdit()
        line.editingFinished.connect(lambda o=option, e=line: self._edited(o, e))
        return line

    def _edited(self, option: OptionSpec, line: QLineEdit) -> None:
        if line.text().strip() != _shown(option.value_of(self._controller.settings())):
            self._save(option, lambda: option.parse(line.text()))

    def _save(self, option: OptionSpec, value: Callable[[], object]) -> None:
        saved = self._guard(
            lambda: self._controller.set_option(option, value()), f"{option.label} saved"
        )
        if not saved:
            self.refresh()  # show the value that is really in effect

    def refresh(self) -> None:
        try:
            settings = self._controller.settings()
        except SettingsError as exc:
            self.message.emit(str(exc))
            return
        for option in self.options:
            editor = self.editors[option.path]
            value = option.value_of(settings)
            editor.blockSignals(True)
            if isinstance(editor, QCheckBox):
                editor.setChecked(bool(value))
            elif isinstance(editor, QComboBox):
                editor.setCurrentText(_shown(value))
            elif isinstance(editor, QLineEdit):
                editor.setText(_shown(value))
            editor.blockSignals(False)


def _shown(value: object) -> str:
    return "" if value is None else str(value)
