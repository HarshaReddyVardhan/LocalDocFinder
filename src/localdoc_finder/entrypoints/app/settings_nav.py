"""The Settings window's frame: a grouped list of pages down the left, the open page on the right.

The page column opens with the page's name and one line on what it holds. The API mirrors the
parts of ``QTabWidget`` the window and its tests use (``addTab``, ``count``, ``tabText``,
``currentIndex``, ``setCurrentIndex``, ``currentChanged``), so callers need not know the shape.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

NAV_WIDTH = 208  # px: fits "Cloud & Privacy" and the group names at the body size
PAGE_ROLE = Qt.ItemDataRole.UserRole  # the page index a row opens; group rows carry none
NAV_MARGINS = (12, 18, 12, 14)
PAGE_COLUMN_MARGINS = (28, 22, 24, 12)


class SettingsNav(QWidget):
    """Grouped navigation on the left, a titled stack of pages on the right."""

    currentChanged = Signal(int)  # noqa: N815  (QTabWidget's name, so callers read the same)

    def __init__(self, wordmark: str, version: str) -> None:
        super().__init__()
        self._titles: list[str] = []
        self._blurbs: list[str] = []
        self._rows: list[int] = []  # list row of each page
        self.list = QListWidget()
        self.list.setObjectName("navList")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self._row_changed)
        self.stack = QStackedWidget()
        self.heading = QLabel("")
        self.heading.setProperty("role", "pageHeading")
        self.blurb = QLabel("")
        self.blurb.setProperty("role", "pageBlurb")
        self.blurb.setWordWrap(True)
        self._footer = QVBoxLayout()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self._build_nav(wordmark, version))
        row.addLayout(self._build_page_column(), 1)

    def _build_nav(self, wordmark: str, version: str) -> QFrame:
        nav = QFrame()
        nav.setObjectName("sideNav")
        nav.setFixedWidth(NAV_WIDTH)
        name = QLabel(wordmark)
        name.setObjectName("navWordmark")
        number = QLabel(version)
        number.setObjectName("navVersion")
        column = QVBoxLayout(nav)
        column.setContentsMargins(*NAV_MARGINS)
        column.setSpacing(0)
        column.addWidget(name)
        column.addWidget(number)
        column.addSpacing(14)
        column.addWidget(self.list, 1)
        return nav

    def _build_page_column(self) -> QVBoxLayout:
        rule = QFrame()
        rule.setObjectName("pageRule")
        rule.setFixedHeight(1)
        column = QVBoxLayout()
        column.setContentsMargins(*PAGE_COLUMN_MARGINS)
        column.setSpacing(4)
        column.addWidget(self.heading)
        column.addWidget(self.blurb)
        column.addSpacing(10)
        column.addWidget(rule)
        column.addWidget(self.stack, 1)
        column.addLayout(self._footer)
        return column

    def add_group(self, title: str) -> None:
        """A quiet group name above the pages that follow; it cannot be selected."""
        item = QListWidgetItem(title)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, "group")
        font = item.font()
        font.setPointSizeF(max(font.pointSizeF() - 1.0, 7.0))
        item.setFont(font)
        self.list.addItem(item)

    def addTab(self, page: QWidget, title: str, blurb: str = "") -> int:  # noqa: N802
        index = self.stack.addWidget(page)
        item = QListWidgetItem(title)
        item.setData(PAGE_ROLE, index)
        self.list.addItem(item)
        self._titles.append(title)
        self._blurbs.append(blurb)
        self._rows.append(self.list.row(item))
        if index == 0:
            self.setCurrentIndex(0)
        return index

    def add_footer(self, widget: QWidget) -> None:
        """A line under the page column (the window's status)."""
        self._footer.addWidget(widget)

    def count(self) -> int:
        return self.stack.count()

    def tabText(self, index: int) -> str:  # noqa: N802
        return self._titles[index]

    def currentIndex(self) -> int:  # noqa: N802
        return self.stack.currentIndex()

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802
        if 0 <= index < len(self._rows):
            self.list.setCurrentRow(self._rows[index])

    def _row_changed(self, row: int) -> None:
        item = self.list.item(row)
        index = item.data(PAGE_ROLE) if item is not None else None
        if not isinstance(index, int):
            return
        self.heading.setText(self._titles[index])
        self.blurb.setText(self._blurbs[index])
        self.blurb.setVisible(bool(self._blurbs[index]))
        if index != self.stack.currentIndex():
            self.stack.setCurrentIndex(index)
            self.currentChanged.emit(index)
