"""The "show in folder" button drawn inside each result row: hand cursor, click and tooltip.

The list draws the button itself (``ResultDelegate``), so mouse events on its viewport are the only
way to know it was hit.
"""

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QHelpEvent, QMouseEvent
from PySide6.QtWidgets import QListWidget, QToolTip

from localdoc_finder.entrypoints.app.controller import ResultRow
from localdoc_finder.entrypoints.app.result_delegate import REVEAL_TIP, ROW_ROLE, ResultDelegate


class RevealButtonFilter(QObject):
    """Event filter on a result list's viewport; active only while ``searching()`` is true."""

    def __init__(
        self, view: QListWidget, searching: Callable[[], bool], reveal: Callable[[], None]
    ) -> None:
        super().__init__(view)
        self._view = view
        self._viewport = view.viewport()  # compared by identity: safe after the C++ side is gone
        self._searching = searching
        self._reveal = reveal  # reveals the list's current row
        view.setMouseTracking(True)  # the folder button shows a hand cursor on hover
        self._viewport.installEventFilter(self)

    def row_at(self, pos: QPoint) -> int:
        """The row whose "show in folder" button is under ``pos``, or -1."""
        item = self._view.itemAt(pos)
        row = item.data(ROW_ROLE) if item is not None else None
        if item is None or not self._searching() or not isinstance(row, ResultRow):
            return -1
        box = ResultDelegate.reveal_box(self._view.visualItemRect(item), row, self._view.font())
        return self._view.row(item) if box.contains(pos) else -1

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if obj is not self._viewport:
            return False
        if isinstance(event, QMouseEvent):
            return self._handle_mouse(event)
        if event.type() == QEvent.Type.ToolTip:
            return self._show_tip(event)  # type: ignore[arg-type]  # a ToolTip event is a QHelpEvent
        return False

    def _handle_mouse(self, event: QMouseEvent) -> bool:
        over = self.row_at(event.position().toPoint()) >= 0
        self._viewport.setCursor(
            Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor
        )
        if event.type() == QEvent.Type.MouseButtonPress and over:
            if event.button() == Qt.MouseButton.LeftButton:
                self._view.setCurrentRow(self.row_at(event.position().toPoint()))
                self._reveal()
            return True
        return False

    def _show_tip(self, event: QHelpEvent) -> bool:
        if self.row_at(event.pos()) < 0:
            return False
        QToolTip.showText(event.globalPos(), REVEAL_TIP, self._view)
        return True
