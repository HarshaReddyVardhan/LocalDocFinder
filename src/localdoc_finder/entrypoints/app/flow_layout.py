"""A layout that wraps its widgets onto new rows, and the width rules the Compare tab follows.

``flow_positions`` and ``is_stacked`` are pure so the wrapping and the narrow-window switch are
unit-tested without a window.
"""

from collections.abc import Sequence

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QLayout, QLayoutItem, QPushButton, QWidget

STACK_BELOW = 640  # px: narrower than this, the documents sit above the answer
FLOW_SPACING = 6
MIN_CHIP_WIDTH = 60  # px: a chip never shrinks below this, however narrow the row


def is_stacked(width: int) -> bool:
    """True when the Compare tab is too narrow to put the documents beside the answer."""
    return width < STACK_BELOW


def flow_positions(
    sizes: Sequence[tuple[int, int]], width: int, spacing: int
) -> tuple[list[tuple[int, int]], int]:
    """Top-left corner of every item, wrapping at ``width``, and the total height used."""
    positions: list[tuple[int, int]] = []
    x = y = row_height = 0
    for item_width, item_height in sizes:
        if x > 0 and x + item_width > width:
            x, y, row_height = 0, y + row_height + spacing, 0
        positions.append((x, y))
        x += item_width + spacing
        row_height = max(row_height, item_height)
    return positions, (y + row_height if sizes else 0)


class FlowLayout(QLayout):
    """Left-to-right rows of widgets, each at its own size; a new row when one does not fit."""

    def __init__(self, parent: QWidget | None = None, spacing: int = FLOW_SPACING) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._gap = spacing

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        margins = self.contentsMargins()
        inner = width - margins.left() - margins.right()
        _, height = flow_positions(self._sizes(), inner, self._gap)
        return height + margins.top() + margins.bottom()

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        inner = rect.marginsRemoved(self.contentsMargins())
        positions, _ = flow_positions(self._sizes(), inner.width(), self._gap)
        for item, (x, y) in zip(self._items, positions, strict=True):
            item.setGeometry(QRect(QPoint(inner.x() + x, inner.y() + y), item.sizeHint()))

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        return size + QSize(margins.left() + margins.right(), margins.top() + margins.bottom())

    def _sizes(self) -> list[tuple[int, int]]:
        hints = [item.sizeHint() for item in self._items]
        return [(hint.width(), hint.height()) for hint in hints]


class FlowBar(QWidget):
    """Buttons in a wrapping row. With ``elide`` a button longer than the row is cut with an
    ellipsis and keeps its full text as a tooltip; otherwise every button shows all its text."""

    def __init__(self, *, elide: bool = False) -> None:
        super().__init__()
        self._elide = elide
        self._buttons: list[QPushButton] = []
        self._full: dict[QPushButton, str] = {}
        self._layout = FlowLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

    def add(self, button: QPushButton) -> None:
        self._full[button] = button.text()
        self._buttons.append(button)
        if self._elide:
            button.setMinimumWidth(MIN_CHIP_WIDTH)
        self._layout.addWidget(button)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._elide:
            self._fit_buttons()

    def _fit_buttons(self) -> None:
        for button in self._buttons:
            full = self._full[button]
            metrics = button.fontMetrics()
            shown = metrics.horizontalAdvance(button.text())
            chrome = button.sizeHint().width() - shown
            room = max(self.width() - chrome, MIN_CHIP_WIDTH - chrome)
            fits = metrics.horizontalAdvance(full) <= room
            text = full if fits else metrics.elidedText(full, Qt.TextElideMode.ElideRight, room)
            if text != button.text():
                button.setText(text)
            button.setToolTip("" if fits else full)
