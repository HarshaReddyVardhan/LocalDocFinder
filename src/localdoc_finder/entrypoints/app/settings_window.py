"""The Settings window: one tab per concern, opened from the tray."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QLabel, QScrollArea, QTabWidget, QVBoxLayout, QWidget

from localdoc_finder.application.indexing.indexing_control import IndexingControl
from localdoc_finder.entrypoints.app.cloud_search import CloudSearchController
from localdoc_finder.entrypoints.app.cloud_tab import CloudTab
from localdoc_finder.entrypoints.app.models_controller import ModelsController
from localdoc_finder.entrypoints.app.models_panel import ModelsPanel
from localdoc_finder.entrypoints.app.settings_controller import SettingsController
from localdoc_finder.entrypoints.app.settings_features import FeaturesTab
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

WINDOW_TITLE = "LocalDoc Finder settings"
WINDOW_SIZE = (720, 560)
MIN_WINDOW_SIZE = (420, 320)  # smaller than any tab's content: a tab scrolls instead of growing
PAGE_MAX_WIDTH = 760  # px: forms keep a readable measure; a wide window grows the margin instead
PAGE_MARGINS = (2, 18, 18, 18)  # inside each tab, clear of the tab rule and the scroll bar
WINDOW_MARGINS = (24, 14, 24, 12)


def tab_title(text: str) -> str:
    """Qt reads ``&`` as a keyboard-shortcut marker (shown as ``_``); ``&&`` is a literal one."""
    return text.replace("&", "&&")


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
        self.tabs = QTabWidget()
        self._pages: list[SettingsTab] = []
        self.indexing = IndexingTab(controller, indexing) if indexing else None
        tabs: list[tuple[str, SettingsTab]] = [("General", self.general)]
        if self.indexing:
            tabs.append(("Indexing", self.indexing))
        for title, page in (
            *tabs,
            ("Features", self.features),
            ("Models & Health", self.models),
            ("Cloud & Privacy", self.cloud),
            ("Updates", self.updates),
            ("Advanced", self.advanced),
            ("About", self.about),
        ):
            self.tabs.addTab(_scrolling(page), tab_title(title))
            self._pages.append(page)
            page.message.connect(self._show_status)
        self.general.hotkey_changed.connect(self.hotkey_changed)
        self.models.panel.cloud_requested.connect(lambda: self.open(self.cloud))
        self.tabs.currentChanged.connect(self._tab_shown)
        self.status = QLabel("")
        self.status.setObjectName("settingsStatus")
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*WINDOW_MARGINS)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.status)
        style_check_boxes(self, scheme_in_use())

    def _show_status(self, text: str) -> None:
        self.status.setText(text)

    def _tab_shown(self, index: int) -> None:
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
