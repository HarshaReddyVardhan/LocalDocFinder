"""The chat's sources: one row per cited file with Open, Copy path and Show in folder buttons.

Row text is the file name and location, then the last two folders; the full path is a tooltip.
Below ``COMPACT_BELOW`` pixels the buttons shrink to icons so a narrow popup keeps them all.
"""

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QAction, QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from localdoc_finder.application.llm.rag import Source
from localdoc_finder.entrypoints.app.chat_log import source_title
from localdoc_finder.entrypoints.app.result_layout import folder_hint
from localdoc_finder.entrypoints.app.theme import TOKENS, Scheme

COMPACT_BELOW = 470  # row width in pixels under which the buttons show icons only
MAX_PANEL_HEIGHT = 190
FOLDER_HINT_DEPTH = 2  # the last two folders; the full path is the tooltip


@dataclass(frozen=True)
class SourceAction:
    label: str
    icon: str
    tip: str


OPEN = SourceAction("Open", "↗", "Open the file")
COPY_PATH = SourceAction("Copy path", "⧉", "Copy the full path")
SHOW = SourceAction("Show in folder", "📁", "Show the file in its folder")
COPY_NAME = SourceAction("Copy file name", "", "Copy the file name")


def sources_style(scheme: Scheme) -> str:
    t = TOKENS[scheme]
    return f"""
QLabel#sourcesTitle {{ color:{t.muted}; font-size:12px; padding:2px 2px 0 2px; }}
QLabel#sourceName {{ color:{t.ink}; }}
QLabel#sourceFolder {{ color:{t.muted}; font-size:12px; }}
QPushButton#sourceAction {{ background:{t.field}; color:{t.ink_2}; border:1px solid {t.rule_2};
    border-radius:5px; padding:2px 9px; min-height:0; font-size:12px; }}
QPushButton#sourceAction:hover {{ background:{t.paper_3}; color:{t.ink}; }}
QPushButton#sourceAction:pressed {{ background:{t.rule}; }}
QPushButton#sourceAction:focus {{ border-color:{t.accent}; }}
QFrame#sourceRow {{ background:transparent; }}
"""


class SourceRow(QFrame):
    """One source: two lines of text on the left, three boxed buttons on the right."""

    chosen = Signal()  # clicked: make this the list's current row
    open_requested = Signal()  # double-clicked
    menu_requested = Signal(QPoint)
    action_requested = Signal(str)  # the action's label

    def __init__(self, source: Source) -> None:
        super().__init__()
        self.setObjectName("sourceRow")
        self.setToolTip(source.path)  # the full path lives here and nowhere on screen
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(
            lambda pos: self.menu_requested.emit(self.mapToGlobal(pos))
        )
        self.title = QLabel(source_title(source))
        self.title.setObjectName("sourceName")
        self.folder = QLabel(folder_hint(source.path, last=FOLDER_HINT_DEPTH))
        self.folder.setObjectName("sourceFolder")
        for label in (self.title, self.folder):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        text = QVBoxLayout()
        text.setSpacing(0)
        text.addWidget(self.title)
        text.addWidget(self.folder)
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 3, 4, 3)
        row.setSpacing(6)
        row.addLayout(text, 1)
        self.buttons = [self._button(action) for action in (OPEN, COPY_PATH, SHOW)]
        for button in self.buttons:
            row.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        self._compact: bool | None = None
        self._set_compact(False)

    def _button(self, action: SourceAction) -> QPushButton:
        button = QPushButton(action.label)
        button.setObjectName("sourceAction")
        button.setProperty("action", action.label)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # typing stays in the question box
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setToolTip(action.tip)
        button.clicked.connect(lambda: self.action_requested.emit(action.label))
        return button

    def _set_compact(self, compact: bool) -> None:
        if compact == self._compact:
            return
        self._compact = compact
        for button, action in zip(self.buttons, (OPEN, COPY_PATH, SHOW), strict=True):
            button.setText(action.icon if compact else action.label)

    @property
    def compact(self) -> bool:
        return bool(self._compact)

    def resizeEvent(self, event: object) -> None:  # noqa: N802
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._set_compact(self.width() < COMPACT_BELOW)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.chosen.emit()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.open_requested.emit()


class SourcesPanel(QWidget):
    """The sources of the newest answer, under the transcript."""

    def __init__(
        self,
        *,
        on_open: Callable[[Source], None],
        on_copy_path: Callable[[Source], None],
        on_show: Callable[[Source], None],
        on_copy_name: Callable[[Source], None],
    ) -> None:
        super().__init__()
        self._handlers: dict[str, Callable[[Source], None]] = {
            OPEN.label: on_open,
            COPY_PATH.label: on_copy_path,
            SHOW.label: on_show,
            COPY_NAME.label: on_copy_name,
        }
        self._sources: list[Source] = []
        title = QLabel("Sources")
        title.setObjectName("sourcesTitle")
        self.list = QListWidget()
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(title)
        layout.addWidget(self.list)
        self.setMaximumHeight(MAX_PANEL_HEIGHT)
        self.setVisible(False)

    def apply_scheme(self, scheme: Scheme) -> None:
        self.setStyleSheet(sources_style(scheme))

    def set_sources(self, sources: list[Source]) -> None:
        self._sources = list(sources)
        self.list.clear()
        for source in self._sources:
            self._add(source)
        self.setVisible(bool(self._sources))

    def current_source(self) -> Source | None:
        row = self.list.currentRow()
        return self._sources[row] if 0 <= row < len(self._sources) else None

    def _add(self, source: Source) -> None:
        row = SourceRow(source)
        item = QListWidgetItem()
        item.setSizeHint(row.sizeHint())
        self.list.addItem(item)
        self.list.setItemWidget(item, row)
        row.chosen.connect(lambda: self.list.setCurrentItem(item))
        row.open_requested.connect(lambda: self._run(OPEN.label, source))
        row.action_requested.connect(lambda label: self._run(label, source))
        row.menu_requested.connect(lambda pos: self._menu(source, item, pos))

    def _run(self, label: str, source: Source) -> None:
        self._handlers[label](source)

    def _menu(self, source: Source, item: QListWidgetItem, pos: QPoint) -> None:
        self.list.setCurrentItem(item)
        menu = QMenu(self)
        actions: dict[QAction, str] = {}
        for action in (OPEN, COPY_PATH, SHOW, COPY_NAME):
            actions[menu.addAction(action.label)] = action.label
        chosen = menu.exec(pos)
        if chosen is not None:
            self._run(actions[chosen], source)
