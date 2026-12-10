"""The Settings window: one page per concern, listed in groups down the left, opened from the
tray."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QWidget

from localdoc_finder.application.indexing.indexing_control import IndexingControl
from localdoc_finder.entrypoints.app.cloud_search import CloudSearchController
from localdoc_finder.entrypoints.app.cloud_tab import CloudTab
from localdoc_finder.entrypoints.app.models_controller import ModelsController
from localdoc_finder.entrypoints.app.models_panel import ModelsPanel
from localdoc_finder.entrypoints.app.settings_controller import SettingsController, app_version
from localdoc_finder.entrypoints.app.settings_features import FeaturesTab
from localdoc_finder.entrypoints.app.settings_nav import SettingsNav
from localdoc_finder.entrypoints.app.settings_tabs import (
    AboutTab,
    AdvancedTab,
    GeneralTab,
    IndexingTab,
    ModelsTab,
    SettingsTab,
    UpdatesTab,
)
from localdoc_finder.entrypoints.app.theme import scheme_in_use, style_check_boxes
from localdoc_finder.entrypoints.app.toast import show_toast

WINDOW_TITLE = "LocalDoc Finder settings"
WINDOW_SIZE = (1000, 640)
MIN_WINDOW_SIZE = (640, 360)  # smaller than any page's content: a page scrolls instead of growing
PAGE_MAX_WIDTH = 760  # px: forms keep a readable measure; a wide window grows the margin instead
PAGE_MARGINS = (0, 16, 16, 16)  # inside each page, clear of the rule above it and the scroll bar

# What each page holds, said once under its name.
BLURBS = {
    "General": "The search hotkey, how the app looks and which drives and folders are indexed.",
    "Indexing": "Progress of the index, and starting, pausing or rebuilding it by hand.",
    "Features": "Search is always on. Switch on the features that answer with a chat model.",
    "Models & Health": "Which model does each job, what is installed, and how the PC is coping.",
    "Cloud & Privacy": "Cloud providers, the jobs they run, and what is hidden before anything "
    "is sent.",
    "Updates": "New versions of LocalDoc Finder, checked for and installed from here.",
    "Advanced": "Every other option, grouped by the part of the app it tunes.",
    "About": "The version, where your data is kept, and removing it.",
}


def _scrolling(page: QWidget) -> QScrollArea:
    """A tab inside a scroll area, so its content can never force the window wider or taller."""
    page.setMaximumWidth(PAGE_MAX_WIDTH)
    if (layout := page.layout()) is not None:
        layout.setContentsMargins(*PAGE_MARGINS)
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(page)
    return area


class SettingsWindow(QWidget):
    hotkey_changed = Signal(str)

    def __init__(
        self,
        controller: SettingsController,
        models: ModelsController,
        *,
        general: GeneralTab | None = None,
        cloud: CloudTab | None = None,
        about: AboutTab | None = None,
        indexing: IndexingControl | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(*WINDOW_SIZE)
        self.setMinimumSize(*MIN_WINDOW_SIZE)
        self.general = general or GeneralTab(controller)
        self.features = FeaturesTab(controller, models)
        self.models = ModelsTab(controller, ModelsPanel(models))
        self.cloud = cloud or CloudTab(controller, search=CloudSearchController(controller, models))
        self.updates = UpdatesTab(controller)
        self.advanced = AdvancedTab(controller)
        self.about = about or AboutTab(controller)
        self.tabs = SettingsNav("LocalDoc Finder", f"Version {app_version()}")
        self._pages: list[SettingsTab] = []
        self.indexing = IndexingTab(controller, indexing) if indexing else None
        search: list[tuple[str, SettingsTab]] = [("General", self.general)]
        if self.indexing:
            search.append(("Indexing", self.indexing))
        search.append(("Features", self.features))
        groups: list[tuple[str, list[tuple[str, SettingsTab]]]] = [
            ("Search and files", search),
            (
                "Models and cloud",
                [("Models & Health", self.models), ("Cloud & Privacy", self.cloud)],
            ),
            (
                "This app",
                [("Updates", self.updates), ("Advanced", self.advanced), ("About", self.about)],
            ),
        ]
        for group, pages in groups:
            self.tabs.add_group(group)
            for title, page in pages:
                self.tabs.addTab(_scrolling(page), title, BLURBS.get(title, ""))
                self._pages.append(page)
                page.message.connect(self._show_status)
                page.toast.connect(self._show_toast)
        self.general.hotkey_changed.connect(self.hotkey_changed)
        self.models.panel.cloud_requested.connect(lambda: self.open(self.cloud))
        self.tabs.currentChanged.connect(self._tab_shown)
        self.status = QLabel("")
        self.status.setObjectName("settingsStatus")
        self.status.setWordWrap(True)
        self.tabs.add_footer(self.status)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs, 1)
        style_check_boxes(self, scheme_in_use())

    def _show_status(self, text: str) -> None:
        self.status.setText(text)

    def _show_toast(self, text: str, kind: str) -> None:
        show_toast(self, text, "error" if kind == "error" else "success")

    def _tab_shown(self, index: int) -> None:
        self.status.clear()  # the last page's message would read as this one's
        # Cloud & Privacy decides which jobs run in the cloud: the Models tab must show it.
        if 0 <= index < len(self._pages) and self._pages[index] is self.models:
            self.models.refresh()

    def open(self, page: SettingsTab | None = None) -> None:
        """Show the window with fresh data (settings may have changed since it last opened),
        on ``page`` if one is given."""
        for tab in self._pages:
            tab.refresh()
        if page is not None:
            self.tabs.setCurrentIndex(self._pages.index(page))
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event: object) -> None:  # noqa: N802
        self.models.panel.deactivate()
        super().closeEvent(event)  # type: ignore[arg-type]
