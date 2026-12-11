"""Widgets of the workspace layout: the sidebar of modes, the inspector and the status bar.

Every action shows its key beside its name, so the keyboard way is always in sight.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from localdoc_finder.entrypoints.app.controller import ResultRow
from localdoc_finder.entrypoints.app.mode_bar import OFF_TIP

SIDEBAR_WIDTH = 240  # px
INSPECTOR_WIDTH = 300  # px
STATUS_HEIGHT = 24  # px
UNIT = 4  # px: every gap and margin is a multiple of it
NO_SELECTION = "Nothing selected.\nPick a result with ↑ ↓ to see its details here."


def key_cap(keys: str) -> QLabel:
    """A key or chord drawn as a small outlined cap."""
    cap = QLabel(keys)
    cap.setObjectName("keyCap")
    cap.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    return cap


def _repolish(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)


class KeyButton(QPushButton):
    """A flat button with its name on the left and its shortcut on the right."""

    def __init__(self, text: str, keys: str, name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(name)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # a click keeps the typing where it was
        self.label = QLabel(text)
        self.label.setObjectName("buttonText")
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.cap = key_cap(keys)
        self.cap.setVisible(bool(keys))
        row = QHBoxLayout(self)
        row.setContentsMargins(2 * UNIT, 0, 2 * UNIT, 0)
        row.setSpacing(2 * UNIT)
        row.addWidget(self.label, 1)
        row.addWidget(self.cap)
        self.toggled.connect(lambda on: self._mark("active", on))
        if name == "inspectorPrimary":
            self._mark("onAccent", True)

    def title(self) -> str:
        return self.label.text()

    def _mark(self, prop: str, on: bool) -> None:
        for part in (self.label, self.cap):
            part.setProperty(prop, on)
            _repolish(part)


class SideNav(QWidget):
    """The modes as a vertical list, one lit; the same interface as the popup's ``ModeBar``."""

    chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._items: dict[str, KeyButton] = {}
        self._shape: list[tuple[str, str, bool]] = []
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(UNIT // 2)

    def set_modes(self, modes: list[tuple[str, str, bool]]) -> None:
        """``(value, title, on)`` in order; mode N is Ctrl+N. The same list again keeps them."""
        if modes == self._shape:
            return
        self._shape = list(modes)
        for item in self._items.values():
            self._group.removeButton(item)
            item.hide()
            item.setParent(None)
            item.deleteLater()
        self._items = {}
        for position, (value, title, on) in enumerate(modes):
            keys = f"Ctrl+{position + 1}" if position < 9 else ""
            item = KeyButton(title, keys, "navItem")
            item.setCheckable(True)
            item.setEnabled(on)
            item.setToolTip("" if on else OFF_TIP.format(title=title))
            item.clicked.connect(lambda _checked=False, v=value: self.chosen.emit(v))
            self._group.addButton(item)
            self._layout.addWidget(item)
            self._items[value] = item

    def values(self) -> list[str]:
        return [value for value, _title, _on in self._shape]

    def set_current(self, value: str) -> None:
        if (item := self._items.get(value)) is not None:
            item.setChecked(True)

    def current_title(self) -> str:
        checked = self._group.checkedButton()
        return checked.title() if isinstance(checked, KeyButton) else ""


@dataclass(frozen=True)
class Sidebar:
    frame: QFrame
    nav: SideNav
    tab_hint: QFrame
    search_button: KeyButton
    settings_button: KeyButton


def build_sidebar(*, on_search: Callable[[], None], on_settings: Callable[[], None]) -> Sidebar:
    """App name, a search trigger, the modes and Settings at the foot."""
    name = QLabel("LocalDoc Finder")
    name.setObjectName("appName")
    search = KeyButton("Search files…", "Ctrl+K", "searchTrigger")
    search.clicked.connect(on_search)
    nav = SideNav()
    tab_hint = QFrame()
    hint_row = QHBoxLayout(tab_hint)
    hint_row.setContentsMargins(2 * UNIT, 0, 2 * UNIT, 0)
    hint_row.setSpacing(2 * UNIT)
    hint_text = QLabel("Next mode")
    hint_text.setObjectName("sectionLabel")
    hint_row.addWidget(hint_text, 1)
    hint_row.addWidget(key_cap("Tab"))
    modes_label = QLabel("MODES")
    modes_label.setObjectName("sectionLabel")
    modes_label.setContentsMargins(2 * UNIT, 0, 0, 0)
    settings = KeyButton("Settings", "Ctrl+,", "navItem")
    settings.clicked.connect(on_settings)
    frame = QFrame()
    frame.setObjectName("sidebar")
    frame.setFixedWidth(SIDEBAR_WIDTH)
    column = QVBoxLayout(frame)
    column.setContentsMargins(2 * UNIT, 2 * UNIT, 2 * UNIT, 2 * UNIT)
    column.setSpacing(UNIT)
    name.setContentsMargins(2 * UNIT, UNIT, 0, UNIT)
    column.addWidget(name)
    column.addWidget(search)
    column.addSpacing(2 * UNIT)
    column.addWidget(modes_label)
    column.addWidget(nav)
    column.addWidget(tab_hint)
    column.addStretch(1)
    column.addWidget(settings)
    return Sidebar(frame, nav, tab_hint, search, settings)


class Inspector(QFrame):
    """Details and actions for the selected result; an explicit empty state otherwise."""

    def __init__(self, actions: list[tuple[str, str, Callable[[], None]]]) -> None:
        """``actions`` are ``(name, keys, call)``; the first is drawn as the primary one."""
        super().__init__()
        self.setObjectName("inspector")
        self.setFixedWidth(INSPECTOR_WIDTH)
        self.name = self._label("inspectorName", selectable=True)
        self.path = self._label("inspectorPath", selectable=True)
        self.snippet = self._label("inspectorSnippet", selectable=True)
        self._values: dict[str, QLabel] = {}
        self.empty = QLabel(NO_SELECTION)
        self.empty.setObjectName("emptyState")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.details = QWidget()
        column = QVBoxLayout(self.details)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2 * UNIT)
        column.addWidget(self.name)
        column.addWidget(self.path)
        column.addLayout(self._fields(("Kind", "Size", "Modified", "Relevance", "Where")))
        match = QLabel("BEST MATCH")
        match.setObjectName("sectionLabel")
        column.addWidget(match)
        column.addWidget(self.snippet)
        self.buttons: list[KeyButton] = []
        for index, (text, keys, call) in enumerate(actions):
            button = KeyButton(text, keys, "inspectorPrimary" if index == 0 else "inspectorAction")
            button.clicked.connect(call)
            self.buttons.append(button)
            column.addWidget(button)
        column.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(3 * UNIT, 3 * UNIT, 3 * UNIT, 3 * UNIT)
        outer.addWidget(self.details)
        outer.addWidget(self.empty, 1)
        self.show_row(None)

    @staticmethod
    def _label(name: str, *, selectable: bool = False) -> QLabel:
        label = QLabel()
        label.setObjectName(name)
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        if selectable:  # names, paths and text can be copied; the chrome cannot
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    def _fields(self, keys: tuple[str, ...]) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(3 * UNIT)
        grid.setVerticalSpacing(UNIT)
        grid.setColumnStretch(1, 1)
        for row, key in enumerate(keys):
            name = QLabel(key)
            name.setObjectName("fieldKey")
            value = self._label("fieldValue")
            grid.addWidget(name, row, 0)
            grid.addWidget(value, row, 1)
            self._values[key] = value
        return grid

    def value(self, key: str) -> str:
        return self._values[key].text()

    def show_row(self, row: ResultRow | None) -> None:
        """Fill in ``row``, or show the empty state for ``None``."""
        self.details.setVisible(row is not None)
        self.empty.setVisible(row is None)
        if row is None:
            return
        self.name.setText(row.name)
        self.path.setText(os.path.normpath(row.path))
        self.snippet.setText(row.snippet or "—")
        for key, text in (
            ("Kind", row.tag),
            ("Size", row.size),
            ("Modified", row.modified),
            ("Relevance", f"{row.relevance}%" if row.relevance else ""),
            ("Where", row.detail.lstrip("· ")),  # the list draws it after the name, with a dot
        ):
            self._values[key].setText(text or "—")


@dataclass(frozen=True)
class StatusBar:
    frame: QFrame
    status: QLabel
    hints: QLabel
    update_button: QPushButton


def build_status_bar(on_restart: Callable[[], None]) -> StatusBar:
    """One quiet line along the bottom: what just happened, the keys, and a pending update."""
    status = QLabel("")
    status.setObjectName("status")
    status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    hints = QLabel("")
    hints.setObjectName("hints")
    update = QPushButton("")
    update.setObjectName("updateButton")
    update.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    update.setCursor(Qt.CursorShape.PointingHandCursor)
    update.clicked.connect(on_restart)
    update.setVisible(False)
    frame = QFrame()
    frame.setObjectName("statusBar")
    frame.setFixedHeight(STATUS_HEIGHT)
    row = QHBoxLayout(frame)
    row.setContentsMargins(3 * UNIT, 0, 3 * UNIT, 0)
    row.setSpacing(4 * UNIT)
    row.addWidget(status, 1)
    row.addWidget(hints)
    row.addWidget(update)
    return StatusBar(frame, status, hints, update)
